from __future__ import annotations

import ast
import json
import math
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nbformat as nbf
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

REPO_ROOT = Path(__file__).resolve().parents[1]
OLD_REPO_ROOT = REPO_ROOT.parent / "grid-ev-advisory"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(OLD_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(OLD_REPO_ROOT))

from solver.run_phase4_mvp_v3 import build_base_net  # noqa: E402

OUTPUT_ROOT = REPO_ROOT / "dashboard" / "public" / "data" / "phase1" / "dashboard_bundle"
LEGACY_OUTPUT_ROOT = REPO_ROOT / "dashboard" / "public" / "data" / "phase1" / "dashboard_bundle_v3_presentation"
SCENARIO_PAYLOAD_ROOT = OUTPUT_ROOT / "scenario_payloads"
WS2_RAW_ROOT = REPO_ROOT / "raw" / "optimise_prime" / "ws2"
TELEMETRY_CACHE_PATH = REPO_ROOT / "dashboard" / ".cache" / "telemetry_activity_summary_v1.json"
TELEMETRY_CHUNK_SIZE = 250_000

VOLTAGE_THRESHOLDS = {
    "v_min_limit": 0.95,
    "v_max_limit": 1.05,
    "v_near_low": 0.97,
    "v_near_high": 1.03,
    "line_loading_limit": 100.0,
    "thermal_near_limit": 90.0,
}

NODE_TYPE_STYLE = {
    "simbench_bus": {"radius": 4, "priority": 1},
    "depot": {"radius": 7, "priority": 3},
    "ukpn_anchor": {"radius": 6, "priority": 2},
}


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def reset_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for child in path.iterdir():
        try:
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        except PermissionError:
            pass


def sanitize_for_json(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(key): sanitize_for_json(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return [sanitize_for_json(item) for item in value.tolist()]
    if isinstance(value, (pd.Series, pd.Index)):
        return [sanitize_for_json(item) for item in value.tolist()]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if pd.isna(value) or not math.isfinite(float(value)):
            return None
        return float(value)
    if isinstance(value, (pd._libs.missing.NAType,)):
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    ensure_parent(path)
    path.write_text(json.dumps(sanitize_for_json(payload), indent=2, allow_nan=False), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    ensure_parent(path)
    path.write_text(text, encoding="utf-8")


def coerce_bool_series(series: pd.Series) -> pd.Series:
    values = series.fillna("").astype(str).str.strip().str.lower()
    return values.isin({"true", "1", "yes", "y", "t"})


def slot_from_timestamp(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series, utc=True, errors="coerce")
    return ts.dt.hour * 2 + (ts.dt.minute // 30)


def load_ev_lookup() -> dict[int, int]:
    table = ds.dataset(REPO_ROOT / "canonical" / "optimise_prime" / "op_vehicle", format="parquet").to_table(columns=["ev_id", "depot_id"])
    frame = table.to_pandas().dropna(subset=["ev_id", "depot_id"]).copy()
    frame["ev_id"] = frame["ev_id"].astype(int)
    frame["depot_id"] = frame["depot_id"].astype(int)
    return frame.drop_duplicates("ev_id").set_index("ev_id")["depot_id"].to_dict()


def load_or_build_telemetry_activity(crosswalk: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if TELEMETRY_CACHE_PATH.exists():
        return json.loads(TELEMETRY_CACHE_PATH.read_text(encoding="utf-8"))

    ev_lookup = load_ev_lookup()
    depot_name_lookup = (
        crosswalk[["depot_id", "depot_name"]]
        .dropna(subset=["depot_id", "depot_name"])
        .assign(depot_id=lambda df: df["depot_id"].astype(int))
        .drop_duplicates("depot_id")
        .set_index("depot_id")["depot_name"]
        .to_dict()
    )
    stats: dict[tuple[int, int], dict[str, float]] = defaultdict(lambda: defaultdict(float))

    def accumulate(pattern: str, usecols: list[str], handler) -> None:
        for file_path in sorted(WS2_RAW_ROOT.glob(pattern)):
            for chunk in pd.read_csv(file_path, sep=";", usecols=usecols, chunksize=TELEMETRY_CHUNK_SIZE):
                if "ev_id" not in chunk.columns:
                    continue
                chunk["ev_id"] = pd.to_numeric(chunk["ev_id"], errors="coerce").astype("Int64")
                chunk["depot_id"] = chunk["ev_id"].map(ev_lookup).astype("Int64")
                chunk = chunk.dropna(subset=["depot_id"]).copy()
                if chunk.empty:
                    continue
                chunk["slot"] = slot_from_timestamp(chunk["utc"] if "utc" in chunk.columns else chunk["measure_timestamp"])
                chunk = chunk.dropna(subset=["slot"]).copy()
                if chunk.empty:
                    continue
                chunk["slot"] = chunk["slot"].astype(int)
                handler(chunk, stats)

    def handle_poslog(chunk: pd.DataFrame, acc: dict[tuple[int, int], dict[str, float]]) -> None:
        chunk["speed"] = pd.to_numeric(chunk["speed"], errors="coerce").fillna(0.0)
        chunk["moving_event_count"] = (chunk["speed"] > 0).astype(int)
        chunk["stationary_event_count"] = (chunk["speed"] <= 0).astype(int)
        rollup = (
            chunk.groupby(["depot_id", "slot"], dropna=False)
            .agg(
                moving_event_count=("moving_event_count", "sum"),
                stationary_event_count=("stationary_event_count", "sum"),
                speed_sum=("speed", "sum"),
                speed_count=("speed", "count"),
            )
            .reset_index()
        )
        for row in rollup.itertuples(index=False):
            key = (int(row.depot_id), int(row.slot))
            acc[key]["moving_event_count"] += float(row.moving_event_count)
            acc[key]["stationary_event_count"] += float(row.stationary_event_count)
            acc[key]["speed_sum"] += float(row.speed_sum)
            acc[key]["speed_count"] += float(row.speed_count)

    def handle_charging(chunk: pd.DataFrame, acc: dict[tuple[int, int], dict[str, float]]) -> None:
        charging_flag = coerce_bool_series(chunk["ngp_payload_hv_battery_is_charging"]) | (pd.to_numeric(chunk["ngp_payload_charging_power"], errors="coerce").fillna(0.0) > 0)
        plugged_flag = coerce_bool_series(chunk["ngp_payload_plug_connected"])
        chunk["charge_power_kw"] = pd.to_numeric(chunk["ngp_payload_charging_power"], errors="coerce").fillna(0.0)
        chunk["charging_event_count"] = charging_flag.astype(int)
        chunk["plugged_event_count"] = plugged_flag.astype(int)
        rollup = (
            chunk.groupby(["depot_id", "slot"], dropna=False)
            .agg(
                charging_event_count=("charging_event_count", "sum"),
                plugged_event_count=("plugged_event_count", "sum"),
                charge_power_kw_sum=("charge_power_kw", "sum"),
                charge_power_samples=("charge_power_kw", "count"),
            )
            .reset_index()
        )
        for row in rollup.itertuples(index=False):
            key = (int(row.depot_id), int(row.slot))
            acc[key]["charging_event_count"] += float(row.charging_event_count)
            acc[key]["plugged_event_count"] += float(row.plugged_event_count)
            acc[key]["charge_power_kw_sum"] += float(row.charge_power_kw_sum)
            acc[key]["charge_power_samples"] += float(row.charge_power_samples)

    def handle_consumption(chunk: pd.DataFrame, acc: dict[tuple[int, int], dict[str, float]]) -> None:
        chunk["consumption_kwh"] = pd.to_numeric(chunk["ngp_payload_vehicle_electric_consumption_kwh"], errors="coerce").fillna(0.0)
        rollup = (
            chunk.groupby(["depot_id", "slot"], dropna=False)
            .agg(
                consumption_kwh_sum=("consumption_kwh", "sum"),
                consumption_samples=("consumption_kwh", "count"),
            )
            .reset_index()
        )
        for row in rollup.itertuples(index=False):
            key = (int(row.depot_id), int(row.slot))
            acc[key]["consumption_kwh_sum"] += float(row.consumption_kwh_sum)
            acc[key]["consumption_samples"] += float(row.consumption_samples)

    accumulate("brand_a_poslog_gp*.csv", ["ev_id", "utc", "speed"], handle_poslog)
    accumulate(
        "brand_a_charging*.csv",
        ["ev_id", "utc", "ngp_payload_hv_battery_is_charging", "ngp_payload_charging_power", "ngp_payload_plug_connected"],
        handle_charging,
    )
    accumulate(
        "brand_a_consumption*.csv",
        ["ev_id", "utc", "ngp_payload_vehicle_electric_consumption_kwh"],
        handle_consumption,
    )

    summary: dict[str, dict[str, Any]] = {}
    for depot_id, depot_name in depot_name_lookup.items():
        depot_payload = {
            "route_status": "unavailable_no_lat_lon_in_raw_telematics",
            "notes": "Raw telematics exposes movement/charging/consumption signals but not latitude/longitude columns, so this dashboard shows real activity intensity rather than physical map routes.",
            "moving_event_count": [0.0] * 48,
            "stationary_event_count": [0.0] * 48,
            "charging_event_count": [0.0] * 48,
            "plugged_event_count": [0.0] * 48,
            "avg_speed_kph": [0.0] * 48,
            "avg_charge_power_kw": [0.0] * 48,
            "avg_consumption_kwh": [0.0] * 48,
        }
        for slot in range(48):
            bucket = stats.get((depot_id, slot), {})
            depot_payload["moving_event_count"][slot] = float(bucket.get("moving_event_count", 0.0))
            depot_payload["stationary_event_count"][slot] = float(bucket.get("stationary_event_count", 0.0))
            depot_payload["charging_event_count"][slot] = float(bucket.get("charging_event_count", 0.0))
            depot_payload["plugged_event_count"][slot] = float(bucket.get("plugged_event_count", 0.0))
            speed_count = bucket.get("speed_count", 0.0)
            charge_samples = bucket.get("charge_power_samples", 0.0)
            consumption_samples = bucket.get("consumption_samples", 0.0)
            depot_payload["avg_speed_kph"][slot] = float(bucket.get("speed_sum", 0.0) / speed_count) if speed_count else 0.0
            depot_payload["avg_charge_power_kw"][slot] = float(bucket.get("charge_power_kw_sum", 0.0) / charge_samples) if charge_samples else 0.0
            depot_payload["avg_consumption_kwh"][slot] = float(bucket.get("consumption_kwh_sum", 0.0) / consumption_samples) if consumption_samples else 0.0
        summary[depot_name] = depot_payload

    ensure_parent(TELEMETRY_CACHE_PATH)
    TELEMETRY_CACHE_PATH.write_text(json.dumps(sanitize_for_json(summary), indent=2), encoding="utf-8")
    return summary


def parse_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def parse_coord_text(text: Any) -> tuple[float | None, float | None]:
    if pd.isna(text):
        return None, None
    try:
        lat_text, lon_text = str(text).split(",")
        return float(lat_text.strip()), float(lon_text.strip())
    except Exception:
        return None, None


def safe_float(value: Any) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except Exception:
        return None


def safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or pd.isna(value):
            return default
        return int(value)
    except Exception:
        return default


def tier_to_label(tier: str) -> int:
    return {"safe": 0, "near": 1, "violation": 2, "infeasible": 3}.get(str(tier), 3)


def build_recent_events(row: pd.Series) -> list[dict[str, Any]]:
    items = [
        {
            "type": "bridge",
            "icon": "hub",
            "color": "secondary",
            "asset_id": row["chosen_ukpn_candidate"],
            "timestamp": "Phase 3",
            "description": f"{row['depot_name']} anchored to UKPN context",
        },
        {
            "type": "surrogate",
            "icon": "account_tree",
            "color": "tertiary",
            "asset_id": row["simbench_network_id"],
            "timestamp": "Phase 3",
            "description": f"Representative SimBench surrogate selected with confidence {row['confidence_score']:.2f}",
        },
        {
            "type": "solver",
            "icon": "bolt",
            "color": "secondary",
            "asset_id": row["primary_injection_node"],
            "timestamp": "Phase 4",
            "description": f"Solver replay completed for {row['scenario_family']}",
        },
    ]
    if pd.notna(row.get("secondary_injection_node")):
        items.append(
            {
                "type": "composition",
                "icon": "device_hub",
                "color": "tertiary",
                "asset_id": row["secondary_injection_node"],
                "timestamp": "Phase 3",
                "description": "Surrogate composition uses two injection nodes inside the selected SimBench feeder",
            }
        )
    if str(row["review_status"]) != "accepted":
        items.append(
            {
                "type": "review",
                "icon": "warning",
                "color": "error",
                "asset_id": row["review_status"],
                "timestamp": "Review",
                "description": "Representative bridge remains reviewable and should not be treated as exact feeder truth",
            }
        )
    return items


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def build_vehicle_presence_timeline(
    depot_row: pd.Series,
    telemetry: dict[str, Any],
) -> dict[str, Any]:
    total_vehicles = safe_int(depot_row.get("vehicle_count_assigned", 0))
    chargepoint_count = safe_int(depot_row.get("chargepoint_count", 0))
    max_charging_slots = max(chargepoint_count * 2, chargepoint_count, 1)
    moving = list(telemetry.get("moving_event_count", [0.0] * 48))
    stationary = list(telemetry.get("stationary_event_count", [0.0] * 48))
    charging = list(telemetry.get("charging_event_count", [0.0] * 48))
    plugged = list(telemetry.get("plugged_event_count", [0.0] * 48))
    avg_speed = list(telemetry.get("avg_speed_kph", [0.0] * 48))
    max_moving = max(moving) if moving else 0.0
    max_stationary = max(stationary) if stationary else 0.0
    max_charging = max(charging) if charging else 0.0
    max_plugged = max(plugged) if plugged else 0.0
    timeline: list[dict[str, Any]] = []

    for slot in range(48):
        moving_ratio = max(
            clamp(avg_speed[slot] / 35.0, 0.0, 1.0),
            clamp(moving[slot] / max(max_moving, 1.0), 0.0, 1.0),
        )
        charging_ratio = max(
            clamp(charging[slot] / max(max_charging, 1.0), 0.0, 1.0),
            clamp(plugged[slot] / max(max_plugged, 1.0), 0.0, 1.0),
        )
        stationary_ratio = clamp(stationary[slot] / max(max_stationary, 1.0), 0.0, 1.0)

        charging_capacity = min(total_vehicles, max_charging_slots)
        estimated_charging = int(round(charging_capacity * math.sqrt(charging_ratio))) if charging_capacity else 0
        if estimated_charging == 0 and charging_capacity and (charging[slot] > 0 or plugged[slot] > 0):
            estimated_charging = 1
        transit_cap = max(1, int(round(total_vehicles * 0.65)))
        estimated_in_transit = int(round(transit_cap * math.sqrt(moving_ratio)))
        if estimated_in_transit == 0 and transit_cap and (moving[slot] > 0 or avg_speed[slot] > 0):
            estimated_in_transit = 1
        estimated_in_transit = min(max(total_vehicles - estimated_charging, 0), estimated_in_transit)

        depot_idle_target = int(round(total_vehicles * (0.22 + 0.45 * stationary_ratio)))
        estimated_at_depot_idle = max(
            0,
            min(total_vehicles - estimated_charging - estimated_in_transit, depot_idle_target),
        )
        estimated_offsite_unknown = max(
            total_vehicles - estimated_charging - estimated_in_transit - estimated_at_depot_idle,
            0,
        )
        assigned = (
            estimated_charging
            + estimated_in_transit
            + estimated_at_depot_idle
            + estimated_offsite_unknown
        )
        if assigned < total_vehicles:
            estimated_at_depot_idle += total_vehicles - assigned
        elif assigned > total_vehicles:
            overflow = assigned - total_vehicles
            reduce_unknown = min(estimated_offsite_unknown, overflow)
            estimated_offsite_unknown -= reduce_unknown
            overflow -= reduce_unknown
            if overflow:
                estimated_at_depot_idle = max(0, estimated_at_depot_idle - overflow)

        timeline.append(
            {
                "slot": slot,
                "charging_count": int(estimated_charging),
                "at_depot_idle_count": int(estimated_at_depot_idle),
                "in_transit_count": int(estimated_in_transit),
                "offsite_unknown_count": int(estimated_offsite_unknown),
                "moving_signal": float(moving[slot]) if slot < len(moving) else 0.0,
                "charging_signal": float(charging[slot]) if slot < len(charging) else 0.0,
                "avg_speed_kph": float(avg_speed[slot]) if slot < len(avg_speed) else 0.0,
            }
        )

    return {
        "simulation_mode": "deterministic_visual_presence_without_true_routes",
        "notes": (
            "Vehicle presence is a presentation-safe simulation derived from depot-assigned vehicle counts, "
            "real charging telemetry intensity, and real movement intensity. It does not claim true GPS routes."
        ),
        "assigned_vehicle_count": total_vehicles,
        "chargepoint_count": chargepoint_count,
        "timeline": timeline,
    }


def clone_geometry_for_depot(
    depot_row: pd.Series,
    bus_df: pd.DataFrame,
    line_df: pd.DataFrame,
    trafo_df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str], list[str], list[str], list[str]]:
    depot_id = int(depot_row["depot_id"])
    depot_prefix = f"d{depot_id:02d}"
    injection_name = str(depot_row["primary_injection_node"])
    secondary_injection_name = None if pd.isna(depot_row.get("secondary_injection_node")) else str(depot_row.get("secondary_injection_node"))
    injection_bus_idx = int(depot_row["primary_bus_idx"])
    anchor_lat = float(depot_row["ukpn_lat"])
    anchor_lon = float(depot_row["ukpn_lon"])
    depot_lat = float(depot_row["lat"])
    depot_lon = float(depot_row["lon"])

    if injection_bus_idx not in bus_df.index:
        injection_bus_idx = int(bus_df.index[0])
    inj_geo = bus_df.loc[injection_bus_idx]
    inj_x = float(inj_geo["lon"])
    inj_y = float(inj_geo["lat"])

    x_span = max(float(bus_df["lon"].max() - bus_df["lon"].min()), 1e-6)
    y_span = max(float(bus_df["lat"].max() - bus_df["lat"].min()), 1e-6)
    max_span = max(x_span, y_span)
    scale = min(0.12, 0.018 / max_span)

    node_records: list[dict[str, Any]] = []
    bus_id_map: dict[str, str] = {}
    for bus_idx, bus in bus_df.iterrows():
        clone_id = f"{depot_prefix}:bus:{bus['name']}"
        clone_lon = anchor_lon + (float(bus["lon"]) - inj_x) * scale
        clone_lat = anchor_lat + (float(bus["lat"]) - inj_y) * scale
        bus_id_map[str(bus["name"])] = clone_id
        node_records.append(
            {
                "bus": clone_id,
                "name": str(bus["name"]),
                "lat": clone_lat,
                "lon": clone_lon,
                "vn_kv": float(bus["vn_kv"]),
                "node_type": "simbench_bus",
                "depot_name": depot_row["depot_name"],
                "simbench_network_id": depot_row["simbench_network_id"],
                "review_status": depot_row["review_status"],
                "confidence": float(depot_row["confidence_score"]),
                "bus_idx": int(bus_idx),
                "is_primary_injection": str(bus["name"]) == injection_name,
                "is_secondary_injection": secondary_injection_name is not None and str(bus["name"]) == secondary_injection_name,
            }
        )

    depot_node_id = f"{depot_prefix}:depot"
    ukpn_node_id = f"{depot_prefix}:ukpn"
    node_records.extend(
        [
            {
                "bus": depot_node_id,
                "name": f"{depot_row['depot_name']} Depot",
                "lat": depot_lat,
                "lon": depot_lon,
                "vn_kv": np.nan,
                "node_type": "depot",
                "depot_name": depot_row["depot_name"],
                "simbench_network_id": depot_row["simbench_network_id"],
                "review_status": depot_row["review_status"],
                "confidence": float(depot_row["confidence_score"]),
                "ukpn_candidate": depot_row["chosen_ukpn_candidate"],
            },
            {
                "bus": ukpn_node_id,
                "name": str(depot_row["candidate_id"]),
                "lat": anchor_lat,
                "lon": anchor_lon,
                "vn_kv": float(depot_row["candidate_voltage_kv"]) if pd.notna(depot_row["candidate_voltage_kv"]) else np.nan,
                "node_type": "ukpn_anchor",
                "depot_name": depot_row["depot_name"],
                "simbench_network_id": depot_row["simbench_network_id"],
                "review_status": depot_row["review_status"],
                "confidence": float(depot_row["confidence_score"]),
                "ukpn_candidate": depot_row["chosen_ukpn_candidate"],
            },
        ]
    )

    edge_records: list[dict[str, Any]] = []
    line_order: list[str] = []
    for line_idx, line in line_df.iterrows():
        from_name = str(bus_df.loc[int(line["from_bus"]), "name"])
        to_name = str(bus_df.loc[int(line["to_bus"]), "name"])
        edge_id = f"{depot_prefix}:line:{line_idx}"
        line_order.append(edge_id)
        edge_records.append(
            {
                "edge_id": edge_id,
                "from_bus": bus_id_map[from_name],
                "to_bus": bus_id_map[to_name],
                "kind": "line",
                "length_km": float(line.get("length_km", np.nan)),
                "simbench_network_id": depot_row["simbench_network_id"],
                "depot_name": depot_row["depot_name"],
            }
        )
    trafo_order: list[str] = []
    for trafo_idx, trafo in trafo_df.iterrows():
        hv_name = str(bus_df.loc[int(trafo["hv_bus"]), "name"])
        lv_name = str(bus_df.loc[int(trafo["lv_bus"]), "name"])
        edge_id = f"{depot_prefix}:trafo:{trafo_idx}"
        trafo_order.append(edge_id)
        edge_records.append(
            {
                "edge_id": edge_id,
                "from_bus": bus_id_map[hv_name],
                "to_bus": bus_id_map[lv_name],
                "kind": "trafo",
                "length_km": np.nan,
                "simbench_network_id": depot_row["simbench_network_id"],
                "depot_name": depot_row["depot_name"],
            }
        )

    injection_clone_id = bus_id_map[injection_name]
    edge_records.extend(
        [
            {
                "edge_id": f"{depot_prefix}:bridge:depot_to_ukpn",
                "from_bus": depot_node_id,
                "to_bus": ukpn_node_id,
                "kind": "bridge",
                "length_km": float(depot_row["distance_km"]) if pd.notna(depot_row["distance_km"]) else np.nan,
                "simbench_network_id": depot_row["simbench_network_id"],
                "depot_name": depot_row["depot_name"],
            },
            {
                "edge_id": f"{depot_prefix}:bridge:ukpn_to_injection",
                "from_bus": ukpn_node_id,
                "to_bus": injection_clone_id,
                "kind": "bridge",
                "length_km": np.nan,
                "simbench_network_id": depot_row["simbench_network_id"],
                "depot_name": depot_row["depot_name"],
            },
        ]
    )
    if secondary_injection_name and secondary_injection_name in bus_id_map:
        edge_records.append(
            {
                "edge_id": f"{depot_prefix}:bridge:ukpn_to_secondary_injection",
                "from_bus": ukpn_node_id,
                "to_bus": bus_id_map[secondary_injection_name],
                "kind": "bridge",
                "length_km": np.nan,
                "simbench_network_id": depot_row["simbench_network_id"],
                "depot_name": depot_row["depot_name"],
            }
        )
    bus_order = [bus_id_map[str(name)] for name in bus_df["name"].tolist()]
    return node_records, edge_records, bus_id_map, bus_order, line_order, trafo_order


def topology_preview(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    bus_nodes = [node for node in nodes if node.get("node_type") == "simbench_bus"]
    if not bus_nodes:
        return [], []
    lat_vals = [node["lat"] for node in bus_nodes]
    lon_vals = [node["lon"] for node in bus_nodes]
    lat_min, lat_max = min(lat_vals), max(lat_vals)
    lon_min, lon_max = min(lon_vals), max(lon_vals)
    lat_span = max(lat_max - lat_min, 1e-6)
    lon_span = max(lon_max - lon_min, 1e-6)
    node_lookup = {node["bus"]: node for node in nodes}
    preview_nodes = []
    for node in nodes:
        if node.get("node_type") not in {"simbench_bus", "depot", "ukpn_anchor"}:
            continue
        preview_nodes.append(
            {
                "label": node["name"],
                "status": "nominal",
                "x": round(((node["lon"] - lon_min) / lon_span) * 80 + 10, 2),
                "y": round(((lat_max - node["lat"]) / lat_span) * 70 + 15, 2),
                "node_type": node.get("node_type"),
            }
        )
    preview_edges = []
    for edge in edges[:120]:
        from_node = node_lookup.get(edge["from_bus"])
        to_node = node_lookup.get(edge["to_bus"])
        if not from_node or not to_node:
            continue
        preview_edges.append(
            {
                "x1": round(((from_node["lon"] - lon_min) / lon_span) * 80 + 10, 2),
                "y1": round(((lat_max - from_node["lat"]) / lat_span) * 70 + 15, 2),
                "x2": round(((to_node["lon"] - lon_min) / lon_span) * 80 + 10, 2),
                "y2": round(((lat_max - to_node["lat"]) / lat_span) * 70 + 15, 2),
                "status": "overload" if edge["kind"] in {"line", "trafo"} else "context",
            }
        )
    return preview_nodes, preview_edges


def build_bundle() -> dict[str, Path]:
    reset_directory(OUTPUT_ROOT)
    SCENARIO_PAYLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    crosswalk = pd.read_csv(REPO_ROOT / "bridge" / "depot_identity_crosswalk_final_v2.csv")
    telemetry_activity = load_or_build_telemetry_activity(crosswalk)
    ukpn_final = pd.read_csv(REPO_ROOT / "bridge" / "depot_to_ukpn_final_v2.csv")
    node_final = pd.read_csv(REPO_ROOT / "bridge" / "depot_to_simbench_node_final_v3.csv")
    manifest = pd.read_csv(REPO_ROOT / "scenarios" / "scenario_manifest_v3.csv")
    summary = pd.read_csv(REPO_ROOT / "solver" / "outputs" / "phase4_mvp_v3" / "scenario_results_summary_v3.csv")
    timeseries = pd.read_parquet(REPO_ROOT / "solver" / "outputs" / "phase4_mvp_v3" / "timeseries_results_v3.parquet")

    bridge = (
        node_final.merge(
            crosswalk[
                [
                    "depot_name",
                    "depot_id",
                    "power_meter_site_id",
                    "lat",
                    "lon",
                    "vehicle_count_assigned",
                    "chargepoint_count",
                ]
            ],
            on=["depot_name", "depot_id", "power_meter_site_id"],
            how="left",
        ).merge(
            ukpn_final[
                [
                    "depot_name",
                    "depot_id",
                    "power_meter_site_id",
                    "chosen_ukpn_candidate",
                    "candidate_id",
                    "candidate_geo_text",
                    "candidate_voltage_kv",
                    "distance_km",
                ]
            ],
            on=["depot_name", "depot_id", "power_meter_site_id"],
            how="left",
        )
    )
    if "confidence_score" not in bridge.columns and "confidence" in bridge.columns:
        bridge["confidence_score"] = bridge["confidence"]
    if "review_status_bridge" not in bridge.columns and "review_status" in bridge.columns:
        bridge["review_status_bridge"] = bridge["review_status"]
    bridge_coords = bridge["candidate_geo_text"].map(parse_coord_text).tolist()
    bridge[["ukpn_lat", "ukpn_lon"]] = pd.DataFrame(bridge_coords, index=bridge.index)

    geometry_cache: dict[int, dict[str, Any]] = {}
    all_nodes: list[dict[str, Any]] = []
    all_edges: list[dict[str, Any]] = []
    union_bus_order: list[str] = []
    union_line_order: list[str] = []
    union_trafo_order: list[str] = []
    for _, depot_row in bridge.iterrows():
        net, _ = build_base_net(str(depot_row["simbench_network_id"]))
        bus_geo = net.bus_geodata.rename(columns={"x": "lon", "y": "lat"}).copy()
        bus_geo["name"] = net.bus["name"].astype(str)
        bus_geo["vn_kv"] = pd.to_numeric(net.bus["vn_kv"], errors="coerce")
        nodes, edges, bus_id_map, bus_order, line_order, trafo_order = clone_geometry_for_depot(depot_row, bus_geo, net.line.copy(), net.trafo.copy())
        topology_nodes, topology_edges = topology_preview(nodes, edges)
        geometry_cache[int(depot_row["depot_id"])] = {
            "bus_id_map": bus_id_map,
            "bus_order": bus_order,
            "line_order": line_order,
            "trafo_order": trafo_order,
            "topology_nodes": topology_nodes,
            "topology_edges": topology_edges,
        }
        all_nodes.extend(nodes)
        all_edges.extend(edges)
        union_bus_order.extend(bus_order)
        union_line_order.extend(line_order)
        union_trafo_order.extend(trafo_order)

    scenario_rows = manifest.merge(summary, on="scenario_id", how="inner")
    scenario_rows["scenario_family"] = scenario_rows.get("scenario_family_y", scenario_rows.get("scenario_family_x"))
    scenario_rows["simbench_network_id"] = scenario_rows.get("simbench_network_id_y", scenario_rows.get("simbench_network_id_x"))
    scenario_rows["primary_injection_node"] = scenario_rows.get("primary_injection_node_y", scenario_rows.get("primary_injection_node_x"))
    scenario_rows["review_status"] = scenario_rows.get("review_status_y", scenario_rows.get("review_status_x"))
    scenario_rows["bridge_variant"] = scenario_rows.get("bridge_variant_y", scenario_rows.get("bridge_variant_x"))
    scenario_rows = scenario_rows.merge(
        bridge[
            [
                "depot_name",
                "depot_id",
                "power_meter_site_id",
                "chosen_ukpn_candidate",
                "candidate_id",
                "distance_km",
                "ukpn_lat",
                "ukpn_lon",
                "vehicle_count_assigned",
                "chargepoint_count",
                "capacity_headroom_percent",
                "capacity_plausibility_status",
                "secondary_injection_node",
                "candidate_mode",
                "composition_used",
            ]
        ],
        on=["depot_name", "depot_id"],
        how="left",
    )
    scenario_rows["power_meter_site_id"] = scenario_rows.get("power_meter_site_id_x", scenario_rows.get("power_meter_site_id_y"))
    scenario_rows["lat"] = scenario_rows.get("lat_x", scenario_rows.get("lat_y"))
    scenario_rows["lon"] = scenario_rows.get("lon_x", scenario_rows.get("lon_y"))

    scenario_summaries = []
    payload_paths = []
    SCENARIO_PAYLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    for stale_payload in SCENARIO_PAYLOAD_ROOT.glob("*.json"):
        try:
            stale_payload.unlink()
        except PermissionError:
            pass
    for _, row in scenario_rows.iterrows():
        depot_id = int(row["depot_id"])
        geom = geometry_cache[depot_id]
        bus_order = geom["bus_order"]
        line_order = geom["line_order"]
        trafo_order = geom["trafo_order"]
        depot_timeseries = timeseries[timeseries["scenario_id"] == row["scenario_id"]].sort_values("step")
        vehicle_presence = build_vehicle_presence_timeline(
            row,
            telemetry_activity.get(str(row["depot_name"]), {}),
        )

        scenario_summaries.append(
            {
                "scenario_id": row["scenario_id"],
                "scenario_name": row["scenario_name"],
                "scenario_family": row["scenario_family"],
                "depot_name": row["depot_name"],
                "simbench_network_id": row["simbench_network_id"],
                "overall_tier": row["overall_tier"],
                "overall_label": tier_to_label(str(row["overall_tier"])),
                "stress_max": float(row["stress_max"]),
                "stress_mean": float(row["stress_mean"]),
                "v_min": float(row["v_min"]),
                "v_max": float(row["v_max"]),
                "max_line_loading": float(row["max_line_loading"]),
                "max_trafo_loading": float(row["max_trafo_loading"]),
                "confidence_score": float(row["confidence_score"]),
                "vehicle_count_assigned": safe_int(row.get("vehicle_count_assigned")),
                "chargepoint_count": safe_int(row.get("chargepoint_count")),
                "review_status": row["review_status"],
                "chosen_ukpn_candidate": row["chosen_ukpn_candidate"],
                "primary_injection_node": row["primary_injection_node"],
                "secondary_injection_node": None if pd.isna(row.get("secondary_injection_node")) else row.get("secondary_injection_node"),
            }
        )

        payload = {
            "scenario_id": row["scenario_id"],
            "scenario_name": row["scenario_name"],
            "scenario_family": row["scenario_family"],
            "depot_name": row["depot_name"],
            "depot_id": depot_id,
            "power_meter_site_id": int(row["power_meter_site_id"]),
            "simbench_network_id": row["simbench_network_id"],
            "primary_injection_node": row["primary_injection_node"],
            "secondary_injection_node": None if pd.isna(row.get("secondary_injection_node")) else row.get("secondary_injection_node"),
            "chosen_ukpn_candidate": row["chosen_ukpn_candidate"],
            "candidate_id": row["candidate_id"],
            "distance_km": float(row["distance_km"]) if pd.notna(row["distance_km"]) else None,
            "overall_tier": row["overall_tier"],
            "overall_label": tier_to_label(str(row["overall_tier"])),
            "voltage_tier": row["voltage_tier"],
            "thermal_tier": row["thermal_tier"],
            "stress_max": float(row["stress_max"]),
            "stress_mean": float(row["stress_mean"]),
            "v_min": float(row["v_min"]),
            "v_max": float(row["v_max"]),
            "max_line_loading": float(row["max_line_loading"]),
            "max_trafo_loading": float(row["max_trafo_loading"]),
            "ev_energy_mwh": float(row["ev_energy_mwh"]),
            "peak_ev_mw": float(row["peak_ev_mw"]),
            "worst_bus_id": int(row["worst_bus_id"]) if pd.notna(row["worst_bus_id"]) else None,
            "worst_line_id": int(row["worst_line_id"]) if pd.notna(row["worst_line_id"]) else None,
            "worst_trafo_id": int(row["worst_trafo_id"]) if pd.notna(row["worst_trafo_id"]) else None,
            "worst_timestep": int(row["worst_timestep"]) if pd.notna(row["worst_timestep"]) else None,
            "buses_safe_pct": float(row["buses_safe_pct"]),
            "buses_near_pct": float(row["buses_near_pct"]),
            "buses_violation_pct": float(row["buses_violation_pct"]),
            "lines_safe_pct": float(row["lines_safe_pct"]),
            "lines_violation_pct": float(row["lines_violation_pct"]),
            "trafos_safe_pct": float(row["trafos_safe_pct"]),
            "trafos_violation_pct": float(row["trafos_violation_pct"]),
            "n_buses_violation": int(row["n_buses_violation"]),
            "n_lines_violation": int(row["n_lines_violation"]),
            "n_trafos_violation": int(row["n_trafos_violation"]),
            "confidence_score": float(row["confidence_score"]),
            "review_status": row["review_status"],
            "bridge_variant": row["bridge_variant"],
            "candidate_mode": row.get("candidate_mode"),
            "composition_used": bool(row.get("composition_used", False)),
            "capacity_headroom_percent": float(row["capacity_headroom_percent"]) if pd.notna(row["capacity_headroom_percent"]) else None,
            "capacity_plausibility_status": row["capacity_plausibility_status"],
            "bus_order": bus_order,
            "line_order": line_order,
            "trafo_order": trafo_order,
            "bus_vmin_over_horizon": parse_list(row["bus_vmin_over_horizon"]),
            "line_loading_max_over_horizon": parse_list(row["line_loading_max_over_horizon"]),
            "trafo_loading_max_over_horizon": parse_list(row["trafo_loading_max_over_horizon"]),
            "timeseries": {
                "time_utc": depot_timeseries["time_utc"].astype(str).tolist(),
                "v_min": depot_timeseries["v_min"].astype(float).tolist(),
                "v_max": depot_timeseries["v_max"].astype(float).tolist(),
                "line_loading_max": depot_timeseries["line_loading_max"].astype(float).tolist(),
                "trafo_loading_max": depot_timeseries["trafo_loading_max"].astype(float).tolist(),
                "stress": depot_timeseries["stress"].astype(float).tolist(),
                "ev_kw": depot_timeseries["ev_kw"].astype(float).tolist(),
                "background_kw": depot_timeseries["background_kw"].astype(float).tolist(),
                "total_kw": (depot_timeseries["ev_kw"].astype(float) + depot_timeseries["background_kw"].astype(float)).tolist(),
            },
            "recent_events": build_recent_events(row),
            "telemetry_activity": telemetry_activity.get(str(row["depot_name"]), {}),
            "vehicle_presence": vehicle_presence,
            "topology_nodes": geom["topology_nodes"],
            "topology_edges": geom["topology_edges"],
            "map_center": [
                safe_float(row["lat"]) if safe_float(row["lat"]) is not None else safe_float(row["ukpn_lat"]),
                safe_float(row["lon"]) if safe_float(row["lon"]) is not None else safe_float(row["ukpn_lon"]),
            ],
            "representative_disclaimer": "Representative hybrid twin only. UKPN anchor and SimBench topology are surrogate context, not exact feeder truth.",
        }
        payload_path = SCENARIO_PAYLOAD_ROOT / f"{row['scenario_id']}.json"
        write_json(payload_path, payload)
        payload_paths.append(payload_path)

    kpis = {
        "scenario_count": len(scenario_summaries),
        "depot_count": int(crosswalk["depot_id"].nunique()),
        "depot_names": sorted(crosswalk["depot_name"].dropna().unique().tolist()),
        "review_count": int(sum(item["review_status"] != "accepted" for item in scenario_summaries)),
        "tier_distribution": pd.Series([item["overall_tier"] for item in scenario_summaries]).value_counts().to_dict(),
        "network_distribution": pd.Series([item["simbench_network_id"] for item in scenario_summaries]).value_counts().to_dict(),
        "composition_count": int(bridge["composition_used"].fillna(False).sum()),
        "telemetry_activity_available_for_depots": int(sum(1 for depot_name in crosswalk["depot_name"].dropna().unique().tolist() if depot_name in telemetry_activity)),
        "representative_disclaimer": "Representative hybrid twin only. Dashboard payload combines manual depot truth, UKPN public context, and SimBench surrogate feeder networks.",
    }
    demo_lookup = {tier: next((item["scenario_id"] for item in scenario_summaries if item["overall_tier"] == tier), None) for tier in ["safe", "near", "violation"]}
    if demo_lookup["violation"] is None and scenario_summaries:
        demo_lookup["violation"] = max(scenario_summaries, key=lambda item: item["stress_max"])["scenario_id"]
    manifest_payload = {
        "version": "v3_presentation",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "DigitalTwin_final phase4_mvp_v3_presentation",
        "time_resolution_minutes": 30,
        "horizon_steps": 48,
        "n_scenarios": len(scenario_summaries),
        "n_buses": len(all_nodes),
        "n_lines": len([edge for edge in all_edges if edge["kind"] == "line"]),
        "n_trafos": len([edge for edge in all_edges if edge["kind"] == "trafo"]),
        "depot_names": sorted(crosswalk["depot_name"].dropna().unique().tolist()),
        "bus_order": union_bus_order,
        "line_order": union_line_order,
        "trafo_order": union_trafo_order,
        "thresholds": VOLTAGE_THRESHOLDS,
        "representative_disclaimer": "Representative hybrid twin only. The rendered feeders are SimBench surrogates anchored to UKPN public context.",
    }

    write_json(OUTPUT_ROOT / "manifest.json", manifest_payload)
    write_json(OUTPUT_ROOT / "nodes.json", all_nodes)
    write_json(OUTPUT_ROOT / "edges.json", all_edges)
    write_json(OUTPUT_ROOT / "scenarios.json", scenario_summaries)
    write_json(OUTPUT_ROOT / "demo_scenarios.json", demo_lookup)
    write_json(OUTPUT_ROOT / "kpis_dataset.json", kpis)

    if LEGACY_OUTPUT_ROOT != OUTPUT_ROOT:
        reset_directory(LEGACY_OUTPUT_ROOT)
        shutil.copytree(OUTPUT_ROOT, LEGACY_OUTPUT_ROOT, dirs_exist_ok=True)

    write_text(
        REPO_ROOT / "reports" / "dashboard_payload_contract_v3_presentation.md",
        "\n".join(
            [
                "# Dashboard Payload Contract v3 Presentation",
                "",
                "- source contract inspected from `dashboard/src/data/loadPhase1.js`, `MapView.jsx`, `FeederOverview.jsx`, and analysis tabs",
                f"- active output path: `{OUTPUT_ROOT.relative_to(REPO_ROOT)}`",
                f"- compatibility mirror: `{LEGACY_OUTPUT_ROOT.relative_to(REPO_ROOT)}`",
                "- bundle files:",
                "  - `manifest.json`",
                "  - `nodes.json`",
                "  - `edges.json`",
                "  - `scenarios.json`",
                "  - `demo_scenarios.json`",
                "  - `kpis_dataset.json`",
                "  - `scenario_payloads/<scenario_id>.json`",
                "",
                "## Notes",
                "",
                "- geometry is cloned per depot so each surrogate SimBench feeder is rendered around the UKPN anchor rather than in raw German coordinates",
                "- composed surrogate placements keep both injection nodes and both bridge edges in the payload",
                "- payloads carry scenario-specific `bus_order`, `line_order`, and `trafo_order` so the dashboard can color only the active surrogate network",
                "- payloads carry `telemetry_activity` summaries from raw Brand A movement / charging / consumption tables; these are real activity signals, not map routes",
                "- payloads carry `vehicle_presence` as a deterministic presentation simulation derived from real telemetry intensity and depot vehicle counts",
                "- depot and UKPN anchor markers are included as explicit nodes with `node_type` metadata",
                "- this remains a representative bridge and does not claim exact feeder truth",
            ]
        ),
    )

    audit_rows = []
    for depot_name in sorted(crosswalk["depot_name"].dropna().unique().tolist()):
        depot_row = crosswalk.loc[crosswalk["depot_name"] == depot_name].iloc[0]
        simulation = build_vehicle_presence_timeline(
            depot_row,
            telemetry_activity.get(depot_name, {}),
        )
        max_charging = max(step["charging_count"] for step in simulation["timeline"])
        max_transit = max(step["in_transit_count"] for step in simulation["timeline"])
        audit_rows.append(
            f"| {depot_name} | {safe_int(depot_row['vehicle_count_assigned'])} | {safe_int(depot_row['chargepoint_count'])} | {max_charging} | {max_transit} | {simulation['simulation_mode']} |"
        )
    write_text(
        REPO_ROOT / "reports" / "dashboard_vehicle_presence_simulation_audit_v1.md",
        "\n".join(
            [
                "# Dashboard Vehicle Presence Simulation Audit v1",
                "",
                "This report documents what is simulated in the dashboard vehicle layer and what remains real.",
                "",
                "## Real inputs",
                "",
                "- real depot coordinates from the repaired depot crosswalk",
                "- real assigned vehicle counts from `bridge/depot_identity_crosswalk_final_v2.csv`",
                "- real charging / movement / consumption intensity from the raw Brand A telematics exports",
                "",
                "## Simulated outputs",
                "",
                "- the per-timestep vehicle state mix rendered on the map",
                "- the pseudo positions of cars around the depot and along the depot-anchor corridor",
                "",
                "## Hard limitation",
                "",
                "- the raw telematics release still does not expose latitude / longitude, so vehicle routes are not exact and are not claimed as exact",
                "",
                "## Per-depot summary",
                "",
                "| Depot | Assigned Vehicles | Chargepoints | Max Charging Markers | Max In-Transit Markers | Mode |",
                "| --- | ---: | ---: | ---: | ---: | --- |",
                *audit_rows,
            ]
        ),
    )

    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        nbf.v4.new_markdown_cell("# Dashboard Payload Generation v3 Presentation"),
        nbf.v4.new_code_cell(
            "from pathlib import Path\nimport json\nroot = Path.cwd()\nbundle = root / 'dashboard' / 'public' / 'data' / 'phase1' / 'dashboard_bundle'\nprint(bundle)"
        ),
        nbf.v4.new_code_cell(
            "for name in ['manifest.json','nodes.json','edges.json','scenarios.json','demo_scenarios.json','kpis_dataset.json']:\n"
            "    path = bundle / name\n"
            "    print(name, path.exists(), path.stat().st_size if path.exists() else None)"
        ),
        nbf.v4.new_code_cell(
            "manifest = json.loads((bundle / 'manifest.json').read_text())\n"
            "scenarios = json.loads((bundle / 'scenarios.json').read_text())\n"
            "nodes = json.loads((bundle / 'nodes.json').read_text())\n"
            "print(manifest)\n"
            "print('scenario_count', len(scenarios))\n"
            "print('node_types', {k: sum(1 for n in nodes if n.get('node_type') == k) for k in sorted({n.get('node_type') for n in nodes})})\n"
            "print('depots in bundle', manifest.get('depot_names'))"
        ),
    ]
    ensure_parent(REPO_ROOT / "notebooks" / "09_dashboard_payload_generation_v3_presentation.ipynb")
    nbf.write(notebook, REPO_ROOT / "notebooks" / "09_dashboard_payload_generation_v3_presentation.ipynb")
    return {
        "bundle_root": OUTPUT_ROOT,
        "legacy_bundle_root": LEGACY_OUTPUT_ROOT,
        "manifest": OUTPUT_ROOT / "manifest.json",
        "notebook": REPO_ROOT / "notebooks" / "09_dashboard_payload_generation_v3_presentation.ipynb",
    }


if __name__ == "__main__":
    outputs = build_bundle()
    print(json.dumps({k: str(v) for k, v in outputs.items()}, indent=2))
