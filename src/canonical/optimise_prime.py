"""Optimise Prime WS2 canonicalization."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from src.canonical.common import (
    CanonicalWriter,
    ForeignKeySpec,
    TableResult,
    TableSpec,
    coerce_bool,
    coerce_numeric,
    ensure_columns,
    extract_socket_ordinal,
    join_days_of_week,
    latest_by_key,
    load_json_message,
    parse_datetime_utc,
    stable_positive_int,
)
from src.config import Config


def write_optimise_prime_tables(config: Config, writer: CanonicalWriter) -> List[TableResult]:
    root = Path(config.raw_lake_path) / "optimise_prime" / "ws2"

    specs = [
        TableSpec("op_depot", "optimise_prime", "Canonical depot dimension.", ["depot_id"], time_columns=["op_timestamp_utc", "deleted_timestamp_utc", "created_timestamp_utc", "updated_timestamp_utc"]),
        TableSpec("op_chargepoint_type", "optimise_prime", "Canonical charge point type dimension.", ["chargepoint_type_id"], time_columns=["op_timestamp_utc", "deleted_timestamp_utc", "created_timestamp_utc", "updated_timestamp_utc"]),
        TableSpec("op_chargepoint", "optimise_prime", "Canonical charge point dimension.", ["chargepoint_id"], foreign_keys=[ForeignKeySpec("depot_id", "op_depot", "depot_id"), ForeignKeySpec("chargepoint_type_id", "op_chargepoint_type", "chargepoint_type_id")], time_columns=["deleted_timestamp_utc", "created_timestamp_utc", "updated_timestamp_utc"]),
        TableSpec("op_chargepoint_socket", "optimise_prime", "Canonical charge point sockets.", ["chargepoint_id", "socket_id"], foreign_keys=[ForeignKeySpec("chargepoint_id", "op_chargepoint", "chargepoint_id")]),
        TableSpec("op_ev_type", "optimise_prime", "Canonical EV type dimension.", ["ev_type_id"], time_columns=["deleted_timestamp_utc", "created_timestamp_utc", "updated_timestamp_utc"]),
        TableSpec("op_vehicle", "optimise_prime", "Canonical EV dimension.", ["ev_id"], foreign_keys=[ForeignKeySpec("depot_id", "op_depot", "depot_id"), ForeignKeySpec("ev_type_id", "op_ev_type", "ev_type_id")], time_columns=["deleted_timestamp_utc", "created_timestamp_utc", "updated_timestamp_utc"]),
        TableSpec("op_site_vehicle_summary", "optimise_prime", "Canonical WS2 summary table 28 EV details by site.", ["depot_name", "vehicle_model", "charge_rate_kw"]),
        TableSpec("op_site_cp_summary", "optimise_prime", "Canonical WS2 summary table 29 chargepoint counts by site.", ["site_name"]),
        TableSpec("op_site_load_profile_summary", "optimise_prime", "Canonical WS2 summary table 32 depot load profile summary.", ["depot_name", "timestamp_utc"], time_columns=["timestamp_utc"]),
        TableSpec("op_building_site", "optimise_prime", "Canonical building site dimension.", ["site_id"], foreign_keys=[ForeignKeySpec("linked_depot_id", "op_depot", "depot_id")]),
        TableSpec("op_building_device", "optimise_prime", "Canonical building device dimension.", ["device_id"], foreign_keys=[ForeignKeySpec("site_id", "op_building_site", "site_id")], time_columns=["valid_from", "valid_to", "created_date", "updated_date"]),
        TableSpec("op_building_load_measurement", "optimise_prime", "Canonical building telemetry.", ["device_id", "measurement_time_utc"], foreign_keys=[ForeignKeySpec("device_id", "op_building_device", "device_id"), ForeignKeySpec("site_id", "op_building_site", "site_id")], time_columns=["measurement_time_utc"]),
        TableSpec("op_cp_measurement", "optimise_prime", "Canonical charge point telemetry.", ["evse_serialnumber", "socket_id", "datapoint_type", "measure_timestamp_utc"], foreign_keys=[ForeignKeySpec("evse_serialnumber", "op_chargepoint", "evse_serialnumber")], time_columns=["measure_timestamp_utc", "received_timestamp_utc"]),
        TableSpec("op_profiled_connection_plan", "optimise_prime", "Canonical profiled connection plan dimension.", ["profiled_connection_plan_id"], foreign_keys=[ForeignKeySpec("depot_id", "op_depot", "depot_id")]),
        TableSpec("op_profiled_connection_interval", "optimise_prime", "Canonical profiled connection intervals.", ["profiled_connection_id"], foreign_keys=[ForeignKeySpec("profiled_connection_plan_id", "op_profiled_connection_plan", "profiled_connection_plan_id"), ForeignKeySpec("depot_id", "op_depot", "depot_id")], time_columns=["op_timestamp_utc"]),
        TableSpec("op_tou_tariff_plan", "optimise_prime", "Canonical TOU tariff plans.", ["electricity_tariff_plan_id"], foreign_keys=[ForeignKeySpec("depot_id", "op_depot", "depot_id")]),
        TableSpec("op_tou_throttle_interval", "optimise_prime", "Canonical TOU throttle intervals.", ["throttle_id"], foreign_keys=[ForeignKeySpec("electricity_tariff_plan_id", "op_tou_tariff_plan", "electricity_tariff_plan_id"), ForeignKeySpec("depot_id", "op_depot", "depot_id")], time_columns=["op_timestamp_utc"]),
        TableSpec("op_flex_plan", "optimise_prime", "Canonical planned flexibility header rows.", ["flexibility_id"], foreign_keys=[ForeignKeySpec("depot_id", "op_depot", "depot_id")], time_columns=["op_timestamp_utc"]),
        TableSpec("op_flex_interval", "optimise_prime", "Canonical planned flexibility intervals.", ["flexibility_event_id"], foreign_keys=[ForeignKeySpec("flexibility_id", "op_flex_plan", "flexibility_id")]),
        TableSpec("op_flex_dispatch", "optimise_prime", "Canonical flexibility dispatch rows.", ["dispatch_row_id"], foreign_keys=[ForeignKeySpec("depot_id", "op_depot", "depot_id")], time_columns=["dispatch_start_timestamp_utc", "dispatch_end_timestamp_utc", "created_timestamp_utc"]),
    ]
    specs_by_name = {spec.name: spec for spec in specs}

    depots_raw = _load_event_messages(sorted(root.glob("depots_*.csv")))
    chargepoint_types_raw = _load_event_messages(sorted(root.glob("cptypes_*.csv")))
    chargepoints_raw = _load_event_messages(sorted(root.glob("chargepoints_*.csv")))
    ev_types_raw = _load_event_messages(sorted(root.glob("evtypes_*.csv")))
    vehicles_raw = _load_event_messages(sorted(root.glob("evehicles_*.csv")))
    tou_raw = _load_event_messages(sorted(root.glob("time_of_use_throttlling_*.csv")))
    flex_plan_raw = _load_event_messages(sorted(root.glob("planned_flexibility_events_*.csv")))
    flex_dispatch_raw = _load_event_messages(sorted(root.glob("flexibility_dispatches_*.csv")))
    building_catalog = _load_catalog_frames(sorted(root.glob("building_catalog_*.csv")))
    site_vehicle_summary = _load_summary_csv(root / "ev_detail_by_site.csv")
    site_cp_summary = _load_summary_csv(root / "cp_counts.csv")
    site_load_profile_summary = _load_summary_csv(root / "load_profiles_dataset.csv")

    depot_frame = _build_depot_dimension(depots_raw)
    writer.write_table(specs_by_name["op_depot"], depot_frame)
    writer.write_table(specs_by_name["op_chargepoint_type"], _build_chargepoint_type_dimension(chargepoint_types_raw))
    chargepoint_frame = _build_chargepoint_dimension(chargepoints_raw)
    writer.write_table(specs_by_name["op_chargepoint"], chargepoint_frame)
    writer.write_table(specs_by_name["op_chargepoint_socket"], _build_chargepoint_socket_dimension(chargepoint_frame))
    writer.write_table(specs_by_name["op_ev_type"], _build_ev_type_dimension(ev_types_raw))
    writer.write_table(specs_by_name["op_vehicle"], _build_vehicle_dimension(vehicles_raw))
    writer.write_table(specs_by_name["op_site_vehicle_summary"], _build_site_vehicle_summary(site_vehicle_summary))
    writer.write_table(specs_by_name["op_site_cp_summary"], _build_site_cp_summary(site_cp_summary))
    writer.write_table(specs_by_name["op_site_load_profile_summary"], _build_site_load_profile_summary(site_load_profile_summary))
    writer.write_table(specs_by_name["op_building_site"], _build_building_site_dimension(building_catalog, depot_frame))
    writer.write_table(specs_by_name["op_building_device"], _build_building_device_dimension(building_catalog))
    _write_building_load_measurements(root, writer, specs_by_name["op_building_load_measurement"])
    _write_cp_measurements(root, writer, specs_by_name["op_cp_measurement"])
    plan_frame, interval_frame = _build_profiled_connections_from_files(
        _latest_snapshot_files(sorted(root.glob("profiled_connections_*.csv")))
    )
    writer.write_table(specs_by_name["op_profiled_connection_plan"], plan_frame)
    writer.write_table(specs_by_name["op_profiled_connection_interval"], interval_frame)
    tou_plan_frame, tou_interval_frame = _build_tou_tables(tou_raw)
    writer.write_table(specs_by_name["op_tou_tariff_plan"], tou_plan_frame)
    writer.write_table(specs_by_name["op_tou_throttle_interval"], tou_interval_frame)
    flex_header_frame, flex_interval_frame = _build_flex_tables(flex_plan_raw)
    writer.write_table(specs_by_name["op_flex_plan"], flex_header_frame)
    writer.write_table(specs_by_name["op_flex_interval"], flex_interval_frame)
    writer.write_table(specs_by_name["op_flex_dispatch"], _build_flex_dispatch_table(flex_dispatch_raw))
    return [writer.result(spec.name) for spec in specs]


def _load_event_messages(files: Iterable[Path]) -> pd.DataFrame:
    records: List[dict] = []
    for file_path in files:
        frame = _read_event_csv(file_path)
        for row_number, row in enumerate(frame.itertuples(index=False), start=1):
            message = load_json_message(getattr(row, "message", "{}"))
            message["_raw_source_file"] = file_path.name
            message["_raw_source_row"] = row_number
            message["_raw_source_key"] = getattr(row, "key", None)
            message["_raw_event_timestamp_utc"] = parse_datetime_utc(getattr(row, "timestamp", None))
            records.append(message)
    return pd.DataFrame(records)


def _load_catalog_frames(files: Iterable[Path]) -> pd.DataFrame:
    frames = []
    for file_path in files:
        frame = _read_simple_csv(file_path)
        frame["raw_source_file"] = file_path.name
        frame["valid_from"] = parse_datetime_utc(frame["valid_from"])
        frame["valid_to"] = parse_datetime_utc(frame["valid_to"])
        frame["created_date"] = parse_datetime_utc(frame["created_date"])
        frame["updated_date"] = parse_datetime_utc(frame["updated_date"])
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    return latest_by_key(combined, "device_id", ["ingestion_id", "updated_date", "created_date"])


def _build_depot_dimension(frame: pd.DataFrame) -> pd.DataFrame:
    latest = latest_by_key(frame, "id", ["_raw_event_timestamp_utc", "_raw_source_file", "_raw_source_row"])
    result = pd.DataFrame(
        {
            "depot_id": coerce_numeric(_series(latest, "id")).astype("Int64"),
            "depot_key": _series(latest, "_raw_source_key"),
            "op_operation": _series(latest, "operation"),
            "op_timestamp_utc": _event_timestamp(latest),
            "depot_type": _series(latest, "Type"),
            "dno_region": _coalesce_series(latest, "DNORegion", "RegionCode", "Region"),
            "connection_point_kva": coerce_numeric(_series(latest, "ConnectionPointKVA")),
            "buffer_kw": coerce_numeric(_series(latest, "BufferKW")),
            "energy_available_warning_pct": coerce_numeric(_series(latest, "EnergyAvailableWarning")),
            "energy_available_error_pct": coerce_numeric(_series(latest, "EnergyAvailableError")),
            "power_meter_id": coerce_numeric(_series(latest, "PowerMeterId")).astype("Int64"),
            "apply_profiled_connection_optimisation": coerce_bool(_series(latest, "ApplyProfiledConnectionOptimisation")),
            "apply_flexibility_optimisation": coerce_bool(_series(latest, "ApplyFlexibilityOptimisation")),
            "apply_prioritisation_optimisation": coerce_bool(_series(latest, "ApplyPrioritisationOptimisation")),
            "send_test_messages": coerce_bool(_series(latest, "SendTestMessages")),
            "headroom_algorithm_id": coerce_numeric(_series(latest, "HeadroomAlgorithmId")).astype("Int64"),
            "schedule_weight_rate": coerce_numeric(_series(latest, "ScheduleWeightRate")),
            "soc_weight_rate": coerce_numeric(_series(latest, "SOCWeightRate")),
            "fleet_id": coerce_numeric(_series(latest, "FleetId")).astype("Int64"),
            "is_deleted": coerce_bool(_series(latest, "IsDeleted")),
            "deleted_timestamp_utc": parse_datetime_utc(_series(latest, "DeletedTimestamp")),
            "created_timestamp_utc": parse_datetime_utc(_series(latest, "CreatedTimestamp")),
            "updated_timestamp_utc": parse_datetime_utc(_series(latest, "UpdatedTimestamp")),
            "raw_source_file": _series(latest, "_raw_source_file"),
            "raw_source_row": coerce_numeric(_series(latest, "_raw_source_row")).astype("Int64"),
            "raw_source_key": _series(latest, "_raw_source_key"),
        }
    )
    # Filter for non-deleted depots only
    result = result[result["is_deleted"] == False].reset_index(drop=True)
    return result[result["depot_id"].notna()].reset_index(drop=True)


def _build_chargepoint_type_dimension(frame: pd.DataFrame) -> pd.DataFrame:
    latest = latest_by_key(frame, "id", ["_raw_event_timestamp_utc", "_raw_source_file", "_raw_source_row"])
    sockets_text = _series(latest, "Sockets").astype("string")
    sockets_numeric = pd.to_numeric(sockets_text.str.extract(r"(\d+)")[0], errors="coerce")
    sockets_named = pd.to_numeric(sockets_text.map({"One": 1, "Two": 2, "Three": 3}), errors="coerce")
    sockets = sockets_numeric.combine_first(sockets_named)
    return pd.DataFrame(
        {
            "chargepoint_type_id": coerce_numeric(_series(latest, "id")).astype("Int64"),
            "op_operation": _series(latest, "operation"),
            "op_timestamp_utc": _event_timestamp(latest),
            "phase": _series(latest, "Phase"),
            "rating_kw": coerce_numeric(_series(latest, "RatingKW")),
            "min_rating_kw": coerce_numeric(_series(latest, "MinRatingKW")),
            "sockets": sockets.astype("Int64"),
            "connector_type": _series(latest, "ConnectorType"),
            "is_deleted": coerce_bool(_series(latest, "IsDeleted")),
            "deleted_timestamp_utc": parse_datetime_utc(_series(latest, "DeletedTimestamp")),
            "created_timestamp_utc": parse_datetime_utc(_series(latest, "CreatedTimestamp")),
            "updated_timestamp_utc": parse_datetime_utc(_series(latest, "UpdatedTimestamp")),
            "raw_source_file": _series(latest, "_raw_source_file"),
            "raw_source_row": coerce_numeric(_series(latest, "_raw_source_row")).astype("Int64"),
            "raw_source_key": _series(latest, "_raw_source_key"),
        }
    )


def _build_chargepoint_dimension(frame: pd.DataFrame) -> pd.DataFrame:
    latest = latest_by_key(frame, "id", ["_raw_event_timestamp_utc", "_raw_source_file", "_raw_source_row"])
    return pd.DataFrame(
        {
            "chargepoint_id": coerce_numeric(_series(latest, "id")).astype("Int64"),
            "depot_id": coerce_numeric(_series(latest, "DepotId")).astype("Int64"),
            "chargepoint_type_id": coerce_numeric(_series(latest, "ChargePointTypeId")).astype("Int64"),
            "name": _series(latest, "Name"),
            "evse_serialnumber": _series(latest, "EVSESerialNumber"),
            "ocpp_version": _series(latest, "OCPPVersion"),
            "firmware_version": _series(latest, "FirmwareVersion"),
            "apply_optimisation": coerce_bool(_series(latest, "ApplyOptimisation")),
            "socket_id": _series(latest, "SocketId"),
            "is_deleted": coerce_bool(_series(latest, "IsDeleted")),
            "deleted_timestamp_utc": parse_datetime_utc(_series(latest, "DeletedTimestamp")),
            "created_timestamp_utc": parse_datetime_utc(_series(latest, "CreatedTimestamp")),
            "updated_timestamp_utc": parse_datetime_utc(_series(latest, "UpdatedTimestamp")),
            "raw_source_file": _series(latest, "_raw_source_file"),
            "raw_source_row": coerce_numeric(_series(latest, "_raw_source_row")).astype("Int64"),
            "raw_source_key": _series(latest, "_raw_source_key"),
        }
    )


def _build_chargepoint_socket_dimension(chargepoints: pd.DataFrame) -> pd.DataFrame:
    sockets = chargepoints[["chargepoint_id", "socket_id", "raw_source_file"]].dropna(subset=["chargepoint_id", "socket_id"]).drop_duplicates().copy()
    sockets["socket_ordinal"] = sockets["socket_id"].map(extract_socket_ordinal).astype("Int64")
    return sockets


def _build_ev_type_dimension(frame: pd.DataFrame) -> pd.DataFrame:
    latest = latest_by_key(frame, "id", ["_raw_event_timestamp_utc", "_raw_source_file", "_raw_source_row"])
    return pd.DataFrame(
        {
            "ev_type_id": coerce_numeric(_series(latest, "id")).astype("Int64"),
            "battery_capacity_kwh": coerce_numeric(_series(latest, "BatteryCapacityKWh")),
            "min_charge_rate_kw": coerce_numeric(_series(latest, "MinChargeRateKW")),
            "max_charge_rate_kw": coerce_numeric(_series(latest, "MaxChargeRateKW")),
            "max_state_charge_pct": coerce_numeric(_series(latest, "MaxStateCharge")),
            "is_deleted": coerce_bool(_series(latest, "IsDeleted")),
            "deleted_timestamp_utc": parse_datetime_utc(_series(latest, "DeletedTimestamp")),
            "created_timestamp_utc": parse_datetime_utc(_series(latest, "CreatedTimestamp")),
            "updated_timestamp_utc": parse_datetime_utc(_series(latest, "UpdatedTimestamp")),
            "raw_source_file": _series(latest, "_raw_source_file"),
            "raw_source_row": coerce_numeric(_series(latest, "_raw_source_row")).astype("Int64"),
            "raw_source_key": _series(latest, "_raw_source_key"),
        }
    )


def _build_vehicle_dimension(frame: pd.DataFrame) -> pd.DataFrame:
    latest = latest_by_key(frame, "id", ["_raw_event_timestamp_utc", "_raw_source_file", "_raw_source_row"])
    registration_date = pd.to_datetime(_series(latest, "RegistrationDate"), format="%m/%Y", errors="coerce")
    return pd.DataFrame(
        {
            "ev_id": coerce_numeric(_series(latest, "id")).astype("Int64"),
            "depot_id": coerce_numeric(_series(latest, "DepotId")).astype("Int64"),
            "ev_type_id": coerce_numeric(_series(latest, "ElectricVehicleTypeId")).astype("Int64"),
            "charging_tag_id": _series(latest, "ChargingTagId"),
            "registration_date": registration_date.dt.date,
            "is_deleted": coerce_bool(_series(latest, "IsDeleted")),
            "deleted_timestamp_utc": parse_datetime_utc(_series(latest, "DeletedTimestamp")),
            "created_timestamp_utc": parse_datetime_utc(_series(latest, "CreatedTimestamp")),
            "updated_timestamp_utc": parse_datetime_utc(_series(latest, "UpdatedTimestamp")),
            "raw_source_file": _series(latest, "_raw_source_file"),
            "raw_source_row": coerce_numeric(_series(latest, "_raw_source_row")).astype("Int64"),
            "raw_source_key": _series(latest, "_raw_source_key"),
        }
    )


def _build_site_vehicle_summary(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["depot_name", "vehicle_model", "vehicle_count", "charge_rate_kw", "raw_source_file"])
    result = pd.DataFrame(
        {
            "depot_name": frame.get("depot_name", pd.Series(dtype="string")).astype("string").str.strip(),
            "vehicle_model": frame.get("model", pd.Series(dtype="string")).astype("string").str.strip(),
            "vehicle_count": coerce_numeric(frame.get("vehicles", pd.Series(dtype="float64"))).astype("Int64"),
            "charge_rate_kw": coerce_numeric(frame.get("charge_rate_kw", pd.Series(dtype="float64"))),
            "raw_source_file": frame.get("raw_source_file", pd.Series(dtype="string")).astype("string"),
        }
    )
    return result.dropna(subset=["depot_name", "vehicle_model"]).drop_duplicates().reset_index(drop=True)


def _build_site_cp_summary(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["site_name", "alfen_twin", "alfen_single", "swarco_twin", "raw_source_file"])
    result = pd.DataFrame(
        {
            "site_name": frame.get("Site", pd.Series(dtype="string")).astype("string").str.strip(),
            "alfen_twin": coerce_numeric(frame.get("Alfen Twin", pd.Series(dtype="float64"))).astype("Int64"),
            "alfen_single": coerce_numeric(frame.get("Alfen Single", pd.Series(dtype="float64"))).astype("Int64"),
            "swarco_twin": coerce_numeric(frame.get("Swarco Twin", pd.Series(dtype="float64"))).astype("Int64"),
            "raw_source_file": frame.get("raw_source_file", pd.Series(dtype="string")).astype("string"),
        }
    )
    return result.dropna(subset=["site_name"]).drop_duplicates().reset_index(drop=True)


def _build_site_load_profile_summary(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "depot_name",
                "timestamp_utc",
                "unmanaged_charging",
                "smart_charging",
                "tou_tariff",
                "profiled_connection",
                "flex_a",
                "flex_b",
                "flex_multi_event",
                "flex_run_time",
                "flex_start_time",
                "flex_success",
                "flex_availability_kwh",
                "flex_utilization_kwh",
                "flex_turndown_ratio",
                "flex_breach_rate",
                "ev_load_kw",
                "min_ev_load_kw",
                "max_ev_load_kw",
                "tariff_norm",
                "raw_source_file",
            ]
        )
    timestamp_series = pd.to_datetime(frame.get("timestamp", pd.Series(dtype="string")), dayfirst=True, utc=True, errors="coerce")
    result = pd.DataFrame(
        {
            "depot_name": frame.get("depot_name", pd.Series(dtype="string")).astype("string").str.strip(),
            "timestamp_utc": timestamp_series,
            "unmanaged_charging": coerce_bool(frame.get("unmanaged_charging", pd.Series(dtype="object"))),
            "smart_charging": coerce_bool(frame.get("smart_charging", pd.Series(dtype="object"))),
            "tou_tariff": coerce_bool(frame.get("tou_tariff", pd.Series(dtype="object"))),
            "profiled_connection": coerce_bool(frame.get("profiled_connection", pd.Series(dtype="object"))),
            "flex_a": coerce_bool(frame.get("flex_a", pd.Series(dtype="object"))),
            "flex_b": coerce_bool(frame.get("flex_b", pd.Series(dtype="object"))),
            "flex_multi_event": coerce_bool(frame.get("flex_multi_event", pd.Series(dtype="object"))),
            "flex_run_time": coerce_bool(frame.get("flex_run_time", pd.Series(dtype="object"))),
            "flex_start_time": frame.get("flex_start_time", pd.Series(dtype="string")).astype("string"),
            "flex_success": coerce_bool(frame.get("flex_success", pd.Series(dtype="object"))),
            "flex_availability_kwh": coerce_numeric(frame.get("flex_availability_kwh", pd.Series(dtype="float64"))),
            "flex_utilization_kwh": coerce_numeric(frame.get("flex_utilization_kwh", pd.Series(dtype="float64"))),
            "flex_turndown_ratio": coerce_numeric(frame.get("flex_turndown_ratio", pd.Series(dtype="float64"))),
            "flex_breach_rate": coerce_numeric(frame.get("flex_breach_rate", pd.Series(dtype="float64"))),
            "ev_load_kw": coerce_numeric(frame.get("ev_load_kw", pd.Series(dtype="float64"))),
            "min_ev_load_kw": coerce_numeric(frame.get("min_ev_load_kw", pd.Series(dtype="float64"))),
            "max_ev_load_kw": coerce_numeric(frame.get("max_ev_load_kw", pd.Series(dtype="float64"))),
            "tariff_norm": coerce_numeric(frame.get("tariff_norm", pd.Series(dtype="float64"))),
            "raw_source_file": frame.get("raw_source_file", pd.Series(dtype="string")).astype("string"),
        }
    )
    return result.dropna(subset=["depot_name", "timestamp_utc"]).drop_duplicates(subset=["depot_name", "timestamp_utc"]).reset_index(drop=True)


def _build_building_site_dimension(catalog: pd.DataFrame, depots: pd.DataFrame) -> pd.DataFrame:
    if catalog.empty:
        return pd.DataFrame(
            columns=[
                "site_id",
                "site_name",
                "linked_depot_id",
                "raw_source_file",
                "site_role_classification",
                "zone_count",
                "panel_count",
                "device_count",
                "panel_name_set",
                "device_category_set",
                "has_mains",
                "has_building_total",
                "has_ev_only_pattern",
                "has_garage_panel",
            ]
        )

    depot_lookup = depots[["depot_id", "power_meter_id"]].dropna().drop_duplicates()
    normalized = catalog.copy()
    normalized["site_id"] = coerce_numeric(normalized["site_id"]).astype("Int64")
    normalized["zone_id"] = coerce_numeric(normalized["zone_id"]).astype("Int64")
    normalized["panel_id"] = coerce_numeric(normalized["panel_id"]).astype("Int64")
    normalized["device_id"] = coerce_numeric(normalized["device_id"]).astype("Int64")
    panel_text = normalized["panel_name"].astype("string").fillna("")
    device_name_text = normalized["device_name"].astype("string").fillna("")
    device_desc_text = normalized["device_description"].astype("string").fillna("")
    device_cat_text = normalized["device_category"].astype("string").fillna("")

    grouped = (
        normalized.sort_values(["site_id", "updated_date", "created_date"])
        .groupby("site_id", dropna=False)
        .agg(
            zone_count=("zone_id", "nunique"),
            panel_count=("panel_id", "nunique"),
            device_count=("device_id", "nunique"),
            panel_name_set=("panel_name", lambda x: sorted(str(v) for v in pd.Series(x).dropna().astype("string").unique() if str(v) != "nan")),
            device_category_set=("device_category", lambda x: list(set(str(v) for v in x.dropna().unique() if str(v) != "nan"))),
            raw_source_file=("raw_source_file", "first")
        )
        .reset_index()
    )

    site_flags = normalized.assign(
        _has_mains=panel_text.str.contains("mains", case=False, na=False) | device_cat_text.str.contains("mains", case=False, na=False),
        _has_building_total=device_name_text.str.contains("building total", case=False, na=False) | device_desc_text.str.contains("building total", case=False, na=False),
        _has_ev=device_name_text.str.contains("ev", case=False, na=False) | panel_text.str.contains("ev", case=False, na=False) | device_desc_text.str.contains("ev", case=False, na=False),
        _has_garage_panel=panel_text.str.contains("garage", case=False, na=False),
    ).groupby("site_id", dropna=False).agg(
        has_mains=("_has_mains", "max"),
        has_building_total=("_has_building_total", "max"),
        has_ev_signal=("_has_ev", "max"),
        has_garage_panel=("_has_garage_panel", "max"),
    ).reset_index()

    grouped = grouped.merge(site_flags, on="site_id", how="left")
    grouped["has_ev_only_pattern"] = grouped["has_ev_signal"].fillna(False) & ~grouped["has_mains"].fillna(False) & ~grouped["has_building_total"].fillna(False)
    grouped["site_role_classification"] = "ambiguous"
    grouped.loc[grouped["has_ev_only_pattern"], "site_role_classification"] = "auxiliary_ev_site"
    grouped.loc[grouped["has_mains"].fillna(False) | grouped["has_building_total"].fillna(False), "site_role_classification"] = "main_building_site"
    grouped["site_name"] = pd.Series([pd.NA] * len(grouped), dtype="string")

    grouped = grouped.merge(
        depot_lookup.rename(columns={"power_meter_id": "site_id", "depot_id": "linked_depot_id"}),
        how="left",
        on="site_id",
    )
    grouped["device_category_set"] = grouped["device_category_set"].map(lambda values: sorted(values) if isinstance(values, list) else values)
    return grouped[
        [
            "site_id",
            "site_name",
            "linked_depot_id",
            "raw_source_file",
            "site_role_classification",
            "zone_count",
            "panel_count",
            "device_count",
            "panel_name_set",
            "device_category_set",
            "has_mains",
            "has_building_total",
            "has_ev_only_pattern",
            "has_garage_panel",
        ]
    ]


def _build_building_device_dimension(catalog: pd.DataFrame) -> pd.DataFrame:
    if catalog.empty:
        return pd.DataFrame(columns=["device_id"])
    frame = catalog.copy()
    for column_name in ("device_id", "site_id", "sequence_sk", "ingestion_id", "zone_id", "panel_id", "version"):
        frame[column_name] = coerce_numeric(frame[column_name]).astype("Int64")
    return ensure_columns(
        frame,
        [
            "device_id",
            "site_id",
            "sequence_sk",
            "ingestion_id",
            "zone_id",
            "zone_name",
            "site_name",
            "panel_id",
            "panel_name",
            "device_name",
            "device_category",
            "device_type",
            "device_electrical_type",
            "device_description",
            "valid_from",
            "valid_to",
            "created_date",
            "updated_date",
            "version",
            "raw_source_file",
        ],
    )


def _write_building_load_measurements(root: Path, writer: CanonicalWriter, spec: TableSpec) -> None:
    files = sorted(root.glob("building_load_measures_*.csv"))
    if not files:
        writer.write_table(spec, pd.DataFrame(columns=[
            "device_id",
            "measurement_time_utc",
            "ingestion_id",
            "site_id",
            "resolution_minutes",
            "current_a",
            "voltage_v",
            "power_w",
            "power_factor",
            "energy_wh",
            "raw_source_file",
        ]))
        return

    writer.begin_table(spec)
    for file_path in files:
        writer.append_arrow_table(spec, _read_building_measurement_table(file_path))


def _write_cp_measurements(root: Path, writer: CanonicalWriter, spec: TableSpec) -> None:
    files = sorted(root.glob("nortech_ihost_measurements_*.csv"))
    if not files:
        writer.write_table(spec, pd.DataFrame(columns=[
            "evse_serialnumber",
            "socket_id",
            "datapoint_type",
            "measure_timestamp_utc",
            "ingestion_id",
            "measure_value",
            "measure_value_boolean",
            "measure_value_string",
            "value_quality",
            "received_timestamp_utc",
            "tag_id",
            "raw_source_file",
        ]))
        return

    writer.begin_table(spec)
    for file_path in files:
        writer.append_arrow_table(spec, _read_cp_measurement_table(file_path))


def _build_profiled_connections(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    plan_rows = []
    interval_rows = []
    for record in frame.to_dict(orient="records"):
        depot_id = _first_present(record, "depotId", "toa_depot_id", "DepotId")
        if depot_id is None:
            continue
        plan_id = stable_positive_int("pc-plan", depot_id)
        plan_rows.append({"profiled_connection_plan_id": plan_id, "depot_id": depot_id})

        intervals = record.get("profiledConnections") or [record]
        for interval in intervals:
            start_dt = parse_datetime_utc(_first_present(interval, "startDate", "depot_capacity_from_timestamp"))
            end_dt = parse_datetime_utc(_first_present(interval, "endDate", "depot_capacity_to_timestamp"))
            interval_rows.append(
                {
                    "profiled_connection_id": stable_positive_int(
                        "pc-interval",
                        depot_id,
                        _first_present(interval, "profiledConnectionId", "id", "depot_capacity_from_timestamp"),
                        _first_present(interval, "depot_capacity_to_timestamp", "endDate"),
                    ),
                    "profiled_connection_plan_id": plan_id,
                    "depot_id": depot_id,
                    "op_operation": _first_present(interval, "operation", "Snapshot") or record.get("operation") or "Snapshot",
                    "op_timestamp_utc": _single_event_timestamp(interval, record),
                    "start_date": start_dt.date() if not pd.isna(start_dt) else pd.NaT,
                    "end_date": end_dt.date() if not pd.isna(end_dt) else pd.NaT,
                    "start_time": start_dt.time() if not pd.isna(start_dt) else pd.NaT,
                    "end_time": end_dt.time() if not pd.isna(end_dt) else pd.NaT,
                    "days_of_week": join_days_of_week(_first_present(interval, "daysOfWeek")),
                    "value_kva": coerce_numeric(pd.Series([_first_present(interval, "valueKVA", "value_kva", "depot_capacity_kVA")])).iloc[0],
                    "raw_source_file": record.get("_raw_source_file"),
                    "raw_source_row": record.get("_raw_source_row"),
                }
            )
    return (
        pd.DataFrame(plan_rows).drop_duplicates(subset=["profiled_connection_plan_id"]),
        pd.DataFrame(interval_rows).drop_duplicates(subset=["profiled_connection_id"]),
    )


def _build_profiled_connections_from_files(files: Iterable[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    plan_rows = {}
    interval_rows = {}

    for file_path in files:
        frame = _read_event_csv(file_path)
        for row_number, row in enumerate(frame.itertuples(index=False), start=1):
            record = load_json_message(getattr(row, "message", "{}"))
            raw_timestamp = parse_datetime_utc(getattr(row, "timestamp", None))
            record["_raw_source_file"] = file_path.name
            record["_raw_source_row"] = row_number
            record["_raw_source_key"] = getattr(row, "key", None)
            record["_raw_event_timestamp_utc"] = raw_timestamp

            depot_id = _first_present(record, "depotId", "toa_depot_id", "DepotId")
            if depot_id is None:
                continue

            plan_id = _first_present(record, "profiledConnectionPlanId", "profiled_connection_plan_id")
            if plan_id is None:
                plan_id = stable_positive_int("pc-plan", depot_id)

            plan_rows[plan_id] = {
                "profiled_connection_plan_id": plan_id,
                "depot_id": depot_id,
                "raw_source_file": file_path.name,
            }

            intervals = record.get("profiledConnections") or [record]
            for interval in intervals:
                start_dt = parse_datetime_utc(_first_present(interval, "startDate", "depot_capacity_from_timestamp"))
                end_dt = parse_datetime_utc(_first_present(interval, "endDate", "depot_capacity_to_timestamp"))
                interval_id = _first_present(interval, "profiledConnectionId", "id", "profiled_connection_id")
                if interval_id is None:
                    interval_id = stable_positive_int(
                        "pc-interval",
                        depot_id,
                        _first_present(interval, "depot_capacity_from_timestamp", "startDate"),
                        _first_present(interval, "depot_capacity_to_timestamp", "endDate"),
                        _first_present(interval, "valueKVA", "value_kva", "depot_capacity_kVA"),
                    )

                interval_rows[interval_id] = {
                    "profiled_connection_id": interval_id,
                    "profiled_connection_plan_id": plan_id,
                    "depot_id": depot_id,
                    "op_operation": _first_present(interval, "operation") or record.get("operation") or "Snapshot",
                    "op_timestamp_utc": _single_event_timestamp(interval, record),
                    "start_date": start_dt.date() if not pd.isna(start_dt) else pd.NaT,
                    "end_date": end_dt.date() if not pd.isna(end_dt) else pd.NaT,
                    "start_time": start_dt.time() if not pd.isna(start_dt) else pd.NaT,
                    "end_time": end_dt.time() if not pd.isna(end_dt) else pd.NaT,
                    "days_of_week": join_days_of_week(_first_present(interval, "daysOfWeek")),
                    "value_kva": coerce_numeric(pd.Series([_first_present(interval, "valueKVA", "value_kva", "depot_capacity_kVA")])).iloc[0],
                    "raw_source_file": file_path.name,
                    "raw_source_row": row_number,
                }

    return (
        _finalize_profiled_plan_frame(pd.DataFrame(plan_rows.values())),
        _finalize_profiled_interval_frame(pd.DataFrame(interval_rows.values())),
    )


def _build_tou_tables(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    plan_rows = []
    interval_rows = []
    for record in frame.to_dict(orient="records"):
        plan_id = _first_present(record, "electricityTariffPlanId", "ElectricityTariffPlanId")
        depot_id = _first_present(record, "depotId", "DepotId")
        throttle_id = _first_present(record, "throttleId", "ThrottleId")
        if plan_id is None or throttle_id is None:
            continue
        plan_rows.append({"electricity_tariff_plan_id": plan_id, "depot_id": depot_id, "raw_source_file": record.get("_raw_source_file")})
        start_dt = parse_datetime_utc(record.get("startDate"))
        end_dt = parse_datetime_utc(record.get("endDate"))
        interval_rows.append(
            {
                "throttle_id": throttle_id,
                "electricity_tariff_plan_id": plan_id,
                "depot_id": depot_id,
                "op_operation": record.get("operation"),
                "op_timestamp_utc": _single_event_timestamp(record, record),
                "start_date": start_dt.date() if not pd.isna(start_dt) else pd.NaT,
                "end_date": end_dt.date() if not pd.isna(end_dt) else pd.NaT,
                "start_time": _safe_time(record.get("startTime")),
                "end_time": _safe_time(record.get("endTime")),
                "days_of_week": join_days_of_week(record.get("daysOfWeek")),
                "reduction_kw_or_pct": coerce_numeric(pd.Series([record.get("reduction")])).iloc[0],
                "raw_source_file": record.get("_raw_source_file"),
                "raw_source_row": record.get("_raw_source_row"),
            }
        )
    plan_frame = pd.DataFrame(plan_rows).drop_duplicates(subset=["electricity_tariff_plan_id"])
    interval_frame = pd.DataFrame(interval_rows).drop_duplicates(subset=["throttle_id"])
    if not plan_frame.empty:
        plan_frame["electricity_tariff_plan_id"] = coerce_numeric(plan_frame["electricity_tariff_plan_id"]).astype("Int64")
        plan_frame["depot_id"] = coerce_numeric(plan_frame["depot_id"]).astype("Int64")
    if not interval_frame.empty:
        interval_frame["throttle_id"] = coerce_numeric(interval_frame["throttle_id"]).astype("Int64")
        interval_frame["electricity_tariff_plan_id"] = coerce_numeric(interval_frame["electricity_tariff_plan_id"]).astype("Int64")
        interval_frame["depot_id"] = coerce_numeric(interval_frame["depot_id"]).astype("Int64")
    return plan_frame, interval_frame


def _build_flex_tables(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    plan_rows = []
    interval_rows = []
    for record in frame.to_dict(orient="records"):
        flexibility_id = _first_present(record, "flexibilityId")
        depot_id = _first_present(record, "depotId")
        if flexibility_id is None:
            continue
        event_date = parse_datetime_utc(record.get("date"))
        plan_rows.append(
            {
                "flexibility_id": flexibility_id,
                "flex_type": record.get("type"),
                "depot_id": depot_id,
                "event_date": event_date.date() if not pd.isna(event_date) else pd.NaT,
                "op_operation": record.get("operation"),
                "op_timestamp_utc": _single_event_timestamp(record, record),
                "raw_source_file": record.get("_raw_source_file"),
                "raw_source_row": record.get("_raw_source_row"),
            }
        )
        intervals = record.get("flexibilityEvents")
        if not isinstance(intervals, list):
            intervals = []
        for interval in intervals:
            interval_rows.append(
                {
                    "flexibility_event_id": _first_present(interval, "flexibilityEventId"),
                    "flexibility_id": flexibility_id,
                    "start_time": _safe_time(interval.get("startTime")),
                    "end_time": _safe_time(interval.get("endTime")),
                    "baseline_kw": coerce_numeric(pd.Series([interval.get("baselineKW")])).iloc[0],
                    "max_ev_headroom_kw": coerce_numeric(pd.Series([interval.get("maxEVHeadroomKW")])).iloc[0],
                    "flexibility_turndown_kw": coerce_numeric(pd.Series([interval.get("flexibilityTurnDownKW")])).iloc[0],
                    "run_time_minutes": coerce_numeric(pd.Series([interval.get("runTime")])).iloc[0],
                    "raw_source_file": record.get("_raw_source_file"),
                    "raw_source_row": record.get("_raw_source_row"),
                }
            )
    plan_frame = pd.DataFrame(plan_rows).drop_duplicates(subset=["flexibility_id"])
    interval_frame = pd.DataFrame(interval_rows).drop_duplicates(subset=["flexibility_event_id"])
    if not plan_frame.empty:
        plan_frame["flexibility_id"] = coerce_numeric(plan_frame["flexibility_id"]).astype("Int64")
        plan_frame["depot_id"] = coerce_numeric(plan_frame["depot_id"]).astype("Int64")
        plan_frame = plan_frame[plan_frame["flexibility_id"].notna()].reset_index(drop=True)
    if not interval_frame.empty:
        interval_frame["flexibility_event_id"] = coerce_numeric(interval_frame["flexibility_event_id"]).astype("Int64")
        interval_frame["flexibility_id"] = coerce_numeric(interval_frame["flexibility_id"]).astype("Int64")
    return plan_frame, interval_frame


def _build_flex_dispatch_table(frame: pd.DataFrame) -> pd.DataFrame:
    dispatch_rows = []
    for record in frame.to_dict(orient="records"):
        dispatches = record.get("dispatches")
        if not isinstance(dispatches, list):
            dispatches = []
        for dispatch in dispatches:
            dispatch_rows.append(
                {
                    "dispatch_row_id": stable_positive_int(
                        "dispatch",
                        dispatch.get("depot_id"),
                        dispatch.get("flexibility_unit_uuid"),
                        dispatch.get("dispatch_start_timestamp"),
                        dispatch.get("dispatch_end_timestamp"),
                        dispatch.get("dispatch_power_kw"),
                    ),
                    "depot_id": dispatch.get("depot_id"),
                    "flexibility_unit_uuid": dispatch.get("flexibility_unit_uuid"),
                    "dispatch_start_timestamp_utc": parse_datetime_utc(dispatch.get("dispatch_start_timestamp")),
                    "dispatch_end_timestamp_utc": parse_datetime_utc(dispatch.get("dispatch_end_timestamp")),
                    "dispatch_power_kw": coerce_numeric(pd.Series([dispatch.get("dispatch_power_kw")])).iloc[0],
                    "created_by": dispatch.get("created_by"),
                    "created_timestamp_utc": parse_datetime_utc(dispatch.get("created_timestamp")),
                    "product_type": dispatch.get("product_type"),
                    "raw_source_file": record.get("_raw_source_file"),
                    "raw_source_row": record.get("_raw_source_row"),
                }
            )
    return pd.DataFrame(dispatch_rows).drop_duplicates(subset=["dispatch_row_id"])


def _series(frame: pd.DataFrame, column_name: str) -> pd.Series:
    if column_name in frame.columns:
        return frame[column_name]
    return pd.Series([pd.NA] * len(frame), index=frame.index, dtype="object")


def _coalesce_series(frame: pd.DataFrame, *column_names: str) -> pd.Series:
    result = pd.Series([pd.NA] * len(frame), index=frame.index, dtype="object")
    for column_name in column_names:
        if column_name in frame.columns:
            result = result.fillna(frame[column_name])
    return result


def _event_timestamp(frame: pd.DataFrame) -> pd.Series:
    parsed = parse_datetime_utc(_series(frame, "timestamp"))
    return parsed.fillna(_series(frame, "_raw_event_timestamp_utc"))


def _single_event_timestamp(record: dict, fallback_record: dict):
    parsed = parse_datetime_utc(record.get("timestamp"))
    return parsed if not pd.isna(parsed) else fallback_record.get("_raw_event_timestamp_utc")


def _first_present(payload: dict, *keys):
    for key in keys:
        if key in payload and payload[key] is not None:
            return payload[key]
    return None


def _safe_time(value: str):
    if value is None or value == "":
        return pd.NaT
    parsed = pd.to_datetime(value, format="%H:%M:%S", errors="coerce")
    return parsed.time() if not pd.isna(parsed) else pd.NaT


def _read_event_csv(file_path: Path) -> pd.DataFrame:
    usecols = lambda column_name: column_name in {"timestamp", "key", "message"}
    try:
        return pd.read_csv(file_path, sep=";", usecols=usecols)
    except Exception:
        return pd.read_csv(file_path, sep=";", engine="python", usecols=usecols)


def _read_simple_csv(file_path: Path) -> pd.DataFrame:
    return pd.read_csv(file_path, sep=";")


def _load_summary_csv(file_path: Path) -> pd.DataFrame:
    if not file_path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(file_path)
    frame["raw_source_file"] = file_path.name
    return frame


def _latest_snapshot_files(files: List[Path]) -> List[Path]:
    if not files:
        return []
    return [sorted(files)[-1]]


def _finalize_profiled_plan_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    result = frame.drop_duplicates(subset=["profiled_connection_plan_id"]).copy()
    result["profiled_connection_plan_id"] = coerce_numeric(result["profiled_connection_plan_id"]).astype("Int64")
    result["depot_id"] = coerce_numeric(result["depot_id"]).astype("Int64")
    result = result[result["depot_id"].notna() & (result["depot_id"] > 0)]
    return result.reset_index(drop=True)


def _finalize_profiled_interval_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    result = frame.drop_duplicates(subset=["profiled_connection_id"]).copy()
    result["profiled_connection_id"] = coerce_numeric(result["profiled_connection_id"]).astype("Int64")
    result["profiled_connection_plan_id"] = coerce_numeric(result["profiled_connection_plan_id"]).astype("Int64")
    result["depot_id"] = coerce_numeric(result["depot_id"]).astype("Int64")
    result = result[result["depot_id"].notna() & (result["depot_id"] > 0)]
    return result.reset_index(drop=True)


def _read_building_measurement_table(file_path: Path) -> pa.Table:
    schema = {
        "device_id": pa.int64(),
        "measurement_time_utc": pa.string(),
        "ingestion_id": pa.int64(),
        "site_id": pa.int64(),
        "resolution_minutes": pa.int64(),
        "current_a": pa.float64(),
        "voltage_v": pa.float64(),
        "power_w": pa.float64(),
        "power_factor": pa.float64(),
        "energy_wh": pa.float64(),
    }
    ordered = [
        "device_id",
        "measurement_time_utc",
        "ingestion_id",
        "site_id",
        "resolution_minutes",
        "current_a",
        "voltage_v",
        "power_w",
        "power_factor",
        "energy_wh",
        "raw_source_file",
    ]
    return _read_arrow_csv_table(file_path, schema=schema, ordered_columns=ordered)


def _read_cp_measurement_table(file_path: Path) -> pa.Table:
    schema = {
        "evse_serialnumber": pa.string(),
        "socket_id": pa.string(),
        "datapoint_type": pa.string(),
        "measure_timestamp_utc": pa.string(),
        "ingestion_id": pa.string(),
        "measure_value": pa.float64(),
        "measure_value_boolean": pa.string(),
        "measure_value_string": pa.string(),
        "value_quality": pa.string(),
        "received_timestamp_utc": pa.string(),
        "tag_id": pa.string(),
    }
    ordered = [
        "evse_serialnumber",
        "socket_id",
        "datapoint_type",
        "measure_timestamp_utc",
        "ingestion_id",
        "measure_value",
        "measure_value_boolean",
        "measure_value_string",
        "value_quality",
        "received_timestamp_utc",
        "tag_id",
        "raw_source_file",
    ]
    return _read_arrow_csv_table(file_path, schema=schema, ordered_columns=ordered)


def _read_arrow_csv_table(
    file_path: Path,
    schema: dict[str, pa.DataType],
    ordered_columns: List[str],
) -> pa.Table:
    convert_options = pacsv.ConvertOptions(
        column_types=schema,
        strings_can_be_null=True,
        null_values=["", "null", "NULL", "None"],
    )
    table = pacsv.read_csv(
        file_path,
        read_options=pacsv.ReadOptions(use_threads=True),
        parse_options=pacsv.ParseOptions(
            delimiter=";",
            invalid_row_handler=lambda row: "skip",
        ),
        convert_options=convert_options,
    )
    if "raw_source_file" not in table.column_names:
        table = table.append_column("raw_source_file", pa.array([file_path.name] * table.num_rows, type=pa.string()))

    arrays = []
    for column_name in ordered_columns:
        if column_name in table.column_names:
            arrays.append(table[column_name])
        else:
            arrays.append(pa.nulls(table.num_rows, type=schema.get(column_name, pa.string())))
    return pa.table(arrays, names=ordered_columns)
