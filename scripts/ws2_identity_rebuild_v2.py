from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import nbformat as nbf
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.canonical.common import coerce_bool, coerce_numeric, latest_by_key, load_json_message, parse_datetime_utc


SEED_COORDINATES = [
    {"depot_name": "Islington", "lat": 51.53533651222617, "lon": -0.08979250370362137},
    {"depot_name": "Bexleyheath", "lat": 51.46310426740161, "lon": 0.13480659605677037},
    {"depot_name": "Camden", "lat": 51.538409746448266, "lon": -0.13474979759957323},
    {"depot_name": "Orpington", "lat": 51.37658026648104, "lon": 0.09861800722514795},
    {"depot_name": "Victoria", "lat": 51.496434614836645, "lon": -0.13739369445385996},
    {"depot_name": "Whitechapel", "lat": 51.51901194140723, "lon": -0.05809622867182608},
    {"depot_name": "Premier Park", "lat": 51.53636788641913, "lon": -0.26952024690039766},
    {"depot_name": "Mount Pleasant", "lat": 51.52507827287702, "lon": -0.11092841252519227},
    {"depot_name": "Dartford", "lat": 51.44441801966684, "lon": 0.20979293995924259},
]

EVENT_PATTERNS = [
    "depots*.csv",
    "chargepoints*.csv",
    "cptypes*.csv",
    "evehicles*.csv",
    "evtypes*.csv",
    "building_catalog*.csv",
    "brand_a_poslog_gp*.csv",
    "brand_a_charging*.csv",
    "brand_a_consumption*.csv",
    "brand_b_measures*.csv",
]

SUMMARY_TABLES = {
    "op_site_vehicle_summary": "raw/optimise_prime/ws2/ev_detail_by_site.csv",
    "op_site_cp_summary": "raw/optimise_prime/ws2/cp_counts.csv",
    "op_site_load_profile_summary": "raw/optimise_prime/ws2/load_profiles_dataset.csv",
}


def load_manifest(project_root: Path) -> pd.DataFrame:
    return pd.read_csv(project_root / "reports" / "ws2_raw_file_manifest_v2.csv")


def manifest_paths(manifest: pd.DataFrame, pattern: str) -> list[Path]:
    rels = manifest.loc[manifest["matched_pattern"] == pattern, "relative_path"].drop_duplicates().tolist()
    return [REPO_ROOT / rel for rel in rels]


def load_event_messages(file_paths: list[Path]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for file_path in sorted(file_paths):
        frame = pd.read_csv(file_path, sep=";", usecols=lambda c: c in {"timestamp", "key", "message"})
        for row_number, row in enumerate(frame.itertuples(index=False), start=1):
            payload = load_json_message(getattr(row, "message", "{}"))
            payload["_raw_source_file"] = file_path.name
            payload["_raw_source_row"] = row_number
            payload["_raw_source_key"] = getattr(row, "key", None)
            payload["_raw_event_timestamp_utc"] = parse_datetime_utc(getattr(row, "timestamp", None))
            rows.append(payload)
    return pd.DataFrame(rows)


def latest_active_snapshot(frame: pd.DataFrame, id_column: str) -> pd.DataFrame:
    latest = latest_by_key(frame, id_column, ["_raw_event_timestamp_utc", "_raw_source_file", "_raw_source_row"]).copy()
    deleted = coerce_bool(_series(latest, "IsDeleted"))
    latest = latest[deleted != True].copy()  # noqa: E712
    return latest[coerce_numeric(_series(latest, id_column)).notna()].reset_index(drop=True)


def latest_chargepoint_socket_snapshot(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    working = frame.copy()
    working["socket_key"] = (
        coerce_numeric(_series(working, "id")).astype("Int64").astype("string")
        + "|"
        + _series(working, "SocketId").astype("string")
    )
    latest = latest_by_key(working, "socket_key", ["_raw_event_timestamp_utc", "_raw_source_file", "_raw_source_row"]).copy()
    deleted = coerce_bool(_series(latest, "IsDeleted"))
    latest = latest[deleted != True].reset_index(drop=True)  # noqa: E712
    return latest


def load_building_catalog(file_paths: list[Path]) -> pd.DataFrame:
    frames = []
    for file_path in sorted(file_paths):
        frame = pd.read_csv(file_path, sep=";")
        frame["raw_source_file"] = file_path.name
        frame["valid_from"] = parse_datetime_utc(frame["valid_from"])
        frame["valid_to"] = parse_datetime_utc(frame["valid_to"])
        frame["created_date"] = parse_datetime_utc(frame["created_date"])
        frame["updated_date"] = parse_datetime_utc(frame["updated_date"])
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    return latest_by_key(combined, "device_id", ["ingestion_id", "updated_date", "created_date"])


def build_active_depot_snapshot(raw_depots: pd.DataFrame) -> pd.DataFrame:
    latest = latest_active_snapshot(raw_depots, "id")
    return pd.DataFrame(
        {
            "depot_id": coerce_numeric(_series(latest, "id")).astype("Int64"),
            "depot_key": _series(latest, "_raw_source_key"),
            "op_operation": _series(latest, "operation"),
            "op_timestamp_utc": parse_datetime_utc(_series(latest, "timestamp")).fillna(_series(latest, "_raw_event_timestamp_utc")),
            "created_timestamp_utc": parse_datetime_utc(_series(latest, "CreatedTimestamp")),
            "updated_timestamp_utc": parse_datetime_utc(_series(latest, "UpdatedTimestamp")),
            "connection_point_kva": coerce_numeric(_series(latest, "ConnectionPointKVA")),
            "power_meter_site_id": coerce_numeric(_series(latest, "PowerMeterId")).astype("Int64"),
            "dno_region": _coalesce_strings(latest, "DNORegion", "RegionCode", "Region"),
            "apply_profiled_connection_optimisation": coerce_bool(_series(latest, "ApplyProfiledConnectionOptimisation")),
            "apply_flexibility_optimisation": coerce_bool(_series(latest, "ApplyFlexibilityOptimisation")),
            "apply_prioritisation_optimisation": coerce_bool(_series(latest, "ApplyPrioritisationOptimisation")),
            "buffer_kw": coerce_numeric(_series(latest, "BufferKW")),
        }
    ).sort_values("depot_id").reset_index(drop=True)


def build_active_cp_type_snapshot(raw_cp_types: pd.DataFrame) -> pd.DataFrame:
    latest = latest_active_snapshot(raw_cp_types, "id")
    sockets_text = _series(latest, "Sockets").astype("string")
    sockets_numeric = pd.to_numeric(sockets_text.str.extract(r"(\d+)")[0], errors="coerce")
    sockets_named = pd.to_numeric(sockets_text.map({"One": 1, "Two": 2, "Three": 3}), errors="coerce")
    socket_count = sockets_numeric.combine_first(sockets_named)
    return pd.DataFrame(
        {
            "chargepoint_type_id": coerce_numeric(_series(latest, "id")).astype("Int64"),
            "rating_kw": coerce_numeric(_series(latest, "RatingKW")),
            "socket_count": socket_count.astype("Int64"),
            "connector_type": _series(latest, "ConnectorType").astype("string"),
            "phase": _series(latest, "Phase").astype("string"),
        }
    )


def build_active_vehicle_snapshot(raw_vehicles: pd.DataFrame) -> pd.DataFrame:
    latest = latest_active_snapshot(raw_vehicles, "id")
    registration_date = pd.to_datetime(_series(latest, "RegistrationDate"), format="%m/%Y", errors="coerce")
    return pd.DataFrame(
        {
            "ev_id": coerce_numeric(_series(latest, "id")).astype("Int64"),
            "depot_id": coerce_numeric(_series(latest, "DepotId")).astype("Int64"),
            "ev_type_id": coerce_numeric(_series(latest, "ElectricVehicleTypeId")).astype("Int64"),
            "charging_tag_id": _series(latest, "ChargingTagId").astype("string"),
            "registration_date": registration_date.dt.date,
            "registration_month": registration_date.dt.strftime("%Y-%m"),
            "raw_source_file": _series(latest, "_raw_source_file").astype("string"),
        }
    )


def build_vehicle_quarantine_snapshot(raw_vehicles: pd.DataFrame) -> pd.DataFrame:
    latest_all = latest_by_key(raw_vehicles, "id", ["_raw_event_timestamp_utc", "_raw_source_file", "_raw_source_row"]).copy()
    latest_all["ev_id"] = coerce_numeric(_series(latest_all, "id")).astype("Int64")
    latest_all["depot_id"] = coerce_numeric(_series(latest_all, "DepotId")).astype("Int64")
    latest_all["operation"] = _series(latest_all, "operation").astype("string")
    latest_all["raw_source_file"] = _series(latest_all, "_raw_source_file").astype("string")
    latest_all["raw_source_row"] = coerce_numeric(_series(latest_all, "_raw_source_row")).astype("Int64")
    quarantine = latest_all[latest_all["depot_id"].isna()].copy()

    historical = raw_vehicles.copy()
    historical["ev_id"] = coerce_numeric(_series(historical, "id")).astype("Int64")
    historical["depot_id"] = coerce_numeric(_series(historical, "DepotId")).astype("Int64")
    historical["ev_type_id"] = coerce_numeric(_series(historical, "ElectricVehicleTypeId")).astype("Int64")
    historical["charging_tag_id"] = _series(historical, "ChargingTagId").astype("string")
    historical["registration_date"] = pd.to_datetime(_series(historical, "RegistrationDate"), format="%m/%Y", errors="coerce").dt.date
    historical["registration_month"] = pd.to_datetime(_series(historical, "RegistrationDate"), format="%m/%Y", errors="coerce").dt.strftime("%Y-%m")

    enriched_history = historical[
        historical["ev_id"].isin(quarantine["ev_id"].dropna())
        & (
            historical["depot_id"].notna()
            | historical["ev_type_id"].notna()
            | historical["charging_tag_id"].notna()
            | historical["registration_date"].notna()
        )
    ].copy()
    if not enriched_history.empty:
        enriched_history = latest_by_key(enriched_history, "ev_id", ["_raw_event_timestamp_utc", "_raw_source_file", "_raw_source_row"])
        quarantine = quarantine.merge(
            enriched_history[["ev_id", "depot_id", "ev_type_id", "charging_tag_id", "registration_date", "registration_month"]],
            on="ev_id",
            how="left",
            suffixes=("", "_historical"),
        )
        quarantine["last_known_depot_id"] = quarantine["depot_id_historical"].astype("Int64")
        quarantine["ev_type_id"] = quarantine["ev_type_id"]
        quarantine["charging_tag_id"] = quarantine["charging_tag_id"]
        quarantine["registration_date"] = quarantine["registration_date"]
        quarantine["registration_month"] = quarantine["registration_month"]
        quarantine = quarantine.drop(columns=["depot_id_historical"])
    else:
        quarantine["last_known_depot_id"] = pd.Series([pd.NA] * len(quarantine), dtype="Int64")
        quarantine["ev_type_id"] = pd.Series([pd.NA] * len(quarantine), dtype="Int64")
        quarantine["charging_tag_id"] = pd.Series([pd.NA] * len(quarantine), dtype="string")
        quarantine["registration_date"] = pd.Series([pd.NaT] * len(quarantine))
        quarantine["registration_month"] = pd.Series([pd.NA] * len(quarantine), dtype="string")

    return quarantine[
        [
            "ev_id",
            "operation",
            "raw_source_file",
            "raw_source_row",
            "last_known_depot_id",
            "ev_type_id",
            "charging_tag_id",
            "registration_date",
            "registration_month",
        ]
    ].sort_values("ev_id").reset_index(drop=True)


def build_active_ev_type_snapshot(raw_ev_types: pd.DataFrame) -> pd.DataFrame:
    latest = latest_active_snapshot(raw_ev_types, "id")
    return pd.DataFrame(
        {
            "ev_type_id": coerce_numeric(_series(latest, "id")).astype("Int64"),
            "battery_capacity_kwh": coerce_numeric(_series(latest, "BatteryCapacityKWh")),
            "max_charge_rate_kw": coerce_numeric(_series(latest, "MaxChargeRateKW")),
            "min_charge_rate_kw": coerce_numeric(_series(latest, "MinChargeRateKW")),
        }
    )


def build_active_chargepoint_snapshot(raw_chargepoints: pd.DataFrame, cp_types: pd.DataFrame) -> pd.DataFrame:
    latest = latest_chargepoint_socket_snapshot(raw_chargepoints)
    result = pd.DataFrame(
        {
            "chargepoint_id": coerce_numeric(_series(latest, "id")).astype("Int64"),
            "depot_id": coerce_numeric(_series(latest, "DepotId")).astype("Int64"),
            "socket_id": _series(latest, "SocketId").astype("string"),
            "chargepoint_type_id": coerce_numeric(_series(latest, "ChargePointTypeId")).astype("Int64"),
            "evse_serialnumber": _series(latest, "EVSESerialNumber").astype("string"),
            "name": _series(latest, "Name").astype("string"),
        }
    )
    return result.merge(cp_types, on="chargepoint_type_id", how="left")


def build_site_profile(building_catalog: pd.DataFrame, depots: pd.DataFrame) -> pd.DataFrame:
    working = building_catalog.copy()
    for column in ("site_id", "zone_id", "panel_id", "device_id"):
        working[column] = coerce_numeric(working[column]).astype("Int64")
    working["panel_name"] = working["panel_name"].astype("string")
    working["device_name"] = working["device_name"].astype("string")
    working["device_description"] = working["device_description"].astype("string")
    working["device_category"] = working["device_category"].astype("string")
    working["has_mains_row"] = (
        working["panel_name"].str.contains("mains", case=False, na=False)
        | working["device_category"].str.contains("mains", case=False, na=False)
    )
    working["has_building_total_row"] = (
        working["device_name"].str.contains("building total", case=False, na=False)
        | working["device_description"].str.contains("building total", case=False, na=False)
    )
    working["has_ev_signal_row"] = (
        working["panel_name"].str.contains("ev", case=False, na=False)
        | working["device_name"].str.contains("ev", case=False, na=False)
        | working["device_description"].str.contains("ev", case=False, na=False)
    )
    working["has_garage_panel_row"] = working["panel_name"].str.contains("garage", case=False, na=False)

    grouped = (
        working.groupby("site_id", dropna=False)
        .agg(
            zone_count=("zone_id", "nunique"),
            panel_count=("panel_id", "nunique"),
            device_count=("device_id", "nunique"),
            panel_name_set=("panel_name", lambda x: " | ".join(sorted(v for v in pd.Series(x).dropna().astype(str).unique()))),
            has_mains=("has_mains_row", "max"),
            has_building_total=("has_building_total_row", "max"),
            has_ev_signal=("has_ev_signal_row", "max"),
            has_garage_panel=("has_garage_panel_row", "max"),
            raw_source_file=("raw_source_file", "first"),
        )
        .reset_index()
    )
    grouped["site_name"] = pd.Series([pd.NA] * len(grouped), dtype="string")
    grouped["linked_depot_id"] = grouped["site_id"].map(
        depots.dropna(subset=["power_meter_site_id"]).set_index("power_meter_site_id")["depot_id"].to_dict()
    ).astype("Int64")
    grouped["has_ev_only_pattern"] = grouped["has_ev_signal"].fillna(False) & ~grouped["has_mains"].fillna(False) & ~grouped["has_building_total"].fillna(False)
    grouped["site_role_classification"] = "ambiguous"
    grouped.loc[grouped["has_ev_only_pattern"], "site_role_classification"] = "auxiliary_ev_site"
    grouped.loc[grouped["has_mains"].fillna(False) | grouped["has_building_total"].fillna(False), "site_role_classification"] = "main_building_site"
    grouped["is_orphan_site"] = grouped["linked_depot_id"].isna()
    grouped["notes"] = ""
    grouped.loc[grouped["site_id"] == 68763, "notes"] = "EV-only monitoring object; keep unresolved/orphan unless later evidence proves a direct depot role."
    grouped.loc[grouped["site_id"] == 63746, "notes"] = "Mixed building+EV site with mains, garage, and EV signatures; strong main-site candidate."
    return grouped.sort_values("site_id").reset_index(drop=True)


def build_depot_identity_profile(
    depots: pd.DataFrame,
    chargepoints: pd.DataFrame,
    vehicles: pd.DataFrame,
    site_profile: pd.DataFrame,
) -> pd.DataFrame:
    cp_rollup = (
        chargepoints.groupby("depot_id", dropna=False)
        .agg(
            chargepoint_count=("chargepoint_id", "nunique"),
            socket_count=("socket_id", "nunique"),
            total_chargepoint_kw=("rating_kw", "sum"),
        )
        .reset_index()
    )
    vehicle_rollup = (
        vehicles.dropna(subset=["depot_id"])
        .groupby("depot_id", dropna=False)
        .agg(vehicle_count_assigned=("ev_id", "nunique"))
        .reset_index()
    )
    site_rollup = site_profile[
        [
            "site_id",
            "linked_depot_id",
            "site_role_classification",
            "zone_count",
            "panel_count",
            "device_count",
            "has_mains",
            "has_building_total",
            "has_ev_only_pattern",
            "is_orphan_site",
            "notes",
        ]
    ].rename(columns={"site_id": "power_meter_site_id"})

    result = (
        depots.merge(cp_rollup, on="depot_id", how="left")
        .merge(vehicle_rollup, on="depot_id", how="left")
        .merge(site_rollup, left_on=["depot_id", "power_meter_site_id"], right_on=["linked_depot_id", "power_meter_site_id"], how="left")
        .drop(columns=["linked_depot_id"])
    )
    result["chargepoint_count"] = result["chargepoint_count"].fillna(0).astype("Int64")
    result["socket_count"] = result["socket_count"].fillna(0).astype("Int64")
    result["vehicle_count_assigned"] = result["vehicle_count_assigned"].fillna(0).astype("Int64")
    result["has_hard_site_link"] = result["power_meter_site_id"].notna()
    return result.sort_values("depot_id").reset_index(drop=True)


def load_summary_tables(project_root: Path) -> dict[str, pd.DataFrame]:
    summary_frames: dict[str, pd.DataFrame] = {}
    for table_name, rel_path in SUMMARY_TABLES.items():
        file_path = project_root / rel_path
        if file_path.exists():
            summary_frames[table_name] = pd.read_csv(file_path)
    return summary_frames


def load_telematics_ev_ids(file_paths: list[Path], sep: str = ";") -> set[int]:
    ev_ids: set[int] = set()
    for file_path in sorted(file_paths):
        try:
            frame = pd.read_csv(file_path, sep=sep, usecols=["ev_id"])
        except ValueError:
            continue
        ids = pd.to_numeric(frame["ev_id"], errors="coerce").dropna().astype(int).tolist()
        ev_ids.update(ids)
    return ev_ids


def build_unassigned_vehicle_quarantine(
    vehicle_quarantine: pd.DataFrame,
    ev_types: pd.DataFrame,
    manifest: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    quarantine = vehicle_quarantine.copy()
    quarantine = quarantine.merge(ev_types, on="ev_type_id", how="left")

    brand_a_poslog_ids = load_telematics_ev_ids(manifest_paths(manifest, "brand_a_poslog_gp*.csv"))
    brand_a_charging_ids = load_telematics_ev_ids(manifest_paths(manifest, "brand_a_charging*.csv"))
    brand_a_consumption_ids = load_telematics_ev_ids(manifest_paths(manifest, "brand_a_consumption*.csv"))
    brand_b_ids = load_telematics_ev_ids(manifest_paths(manifest, "brand_b_measures*.csv"))
    quarantine_ids = set(quarantine["ev_id"].dropna().astype(int).tolist())

    telemetry_summary = {
        "brand_a_poslog_gp": len(quarantine_ids & brand_a_poslog_ids),
        "brand_a_charging": len(quarantine_ids & brand_a_charging_ids),
        "brand_a_consumption": len(quarantine_ids & brand_a_consumption_ids),
        "brand_b_measures": len(quarantine_ids & brand_b_ids),
    }
    telemetry_summary["any_telematics"] = len(
        quarantine_ids & (brand_a_poslog_ids | brand_a_charging_ids | brand_a_consumption_ids | brand_b_ids)
    )

    ev_type_distribution = (
        quarantine.groupby(["ev_type_id", "battery_capacity_kwh", "max_charge_rate_kw"], dropna=False)
        .agg(vehicle_count=("ev_id", "nunique"))
        .reset_index()
        .sort_values(["vehicle_count", "ev_type_id"], ascending=[False, True])
    )
    registration_distribution = (
        quarantine.groupby("registration_month", dropna=False)
        .agg(vehicle_count=("ev_id", "nunique"))
        .reset_index()
        .sort_values(["vehicle_count", "registration_month"], ascending=[False, True])
    )

    summary = {
        "vehicle_count": int(quarantine["ev_id"].nunique()),
        "charging_tag_present_count": int(quarantine["charging_tag_id"].notna().sum()),
        "charging_tag_missing_count": int(quarantine["charging_tag_id"].isna().sum()),
        "latest_delete_operation_count": int(quarantine["operation"].eq("Delete").sum()),
        "telematics_summary": telemetry_summary,
        "ev_type_distribution": ev_type_distribution.to_dict(orient="records"),
        "registration_distribution": registration_distribution.to_dict(orient="records"),
    }
    return quarantine, summary


def write_quarantine_report(report_path: Path, quarantine_summary: dict[str, Any]) -> None:
    lines = [
        "# Unassigned Vehicle Quarantine Report v2",
        "",
        f"- NULL-depot vehicle count: `{quarantine_summary['vehicle_count']}`",
        f"- Charging tag present: `{quarantine_summary['charging_tag_present_count']}`",
        f"- Charging tag missing: `{quarantine_summary['charging_tag_missing_count']}`",
        f"- Latest records that are sparse delete events: `{quarantine_summary['latest_delete_operation_count']}`",
        "",
        "## Telematics Availability",
        "",
    ]
    for key, value in quarantine_summary["telematics_summary"].items():
        lines.append(f"- `{key}`: `{value}` vehicle(s)")
    lines.extend(["", "## EV Type Distribution", ""])
    for row in quarantine_summary["ev_type_distribution"]:
        lines.append(
            f"- `ev_type_id {row['ev_type_id']}` battery `{row['battery_capacity_kwh']}` kWh max charge `{row['max_charge_rate_kw']}` kW: `{row['vehicle_count']}` vehicle(s)"
        )
    lines.extend(["", "## Registration Month Distribution", ""])
    for row in quarantine_summary["registration_distribution"]:
        month = row["registration_month"] if pd.notna(row["registration_month"]) else "missing"
        lines.append(f"- `{month}`: `{row['vehicle_count']}` vehicle(s)")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_site_role_report(report_path: Path, site_profile: pd.DataFrame) -> None:
    orphan_count = int(site_profile["is_orphan_site"].sum())
    site_68763 = site_profile.loc[site_profile["site_id"] == 68763]
    looks_auxiliary = bool(site_68763["site_role_classification"].eq("auxiliary_ev_site").any())
    lines = [
        "# Site Role Classification v2",
        "",
        f"- Site count: `{len(site_profile)}`",
        f"- Orphan site count: `{orphan_count}`",
        f"- Site `68763` looks auxiliary: `{looks_auxiliary}`",
        "",
        "## Site Table",
        "",
        "| site_id | linked_depot_id | role | orphan | has_mains | has_building_total | has_ev_only_pattern | notes |",
        "|---:|---:|---|---|---|---|---|---|",
    ]
    for row in site_profile.sort_values("site_id").to_dict(orient="records"):
        lines.append(
            f"| {int(row['site_id'])} | {'' if pd.isna(row['linked_depot_id']) else int(row['linked_depot_id'])} | "
            f"{row['site_role_classification']} | {bool(row['is_orphan_site'])} | {bool(row['has_mains'])} | "
            f"{bool(row['has_building_total'])} | {bool(row['has_ev_only_pattern'])} | {row['notes'] or ''} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_notebook(
    notebook_path: Path,
    manifest: pd.DataFrame,
    active_depots: pd.DataFrame,
    depot_identity: pd.DataFrame,
    site_profile: pd.DataFrame,
    quarantine_summary: dict[str, Any],
) -> None:
    {
        pattern: manifest.loc[manifest["matched_pattern"] == pattern, "relative_path"].drop_duplicates().tolist()
        for pattern in EVENT_PATTERNS
    }
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# WS2 Identity Rebuild v2\n\nThis notebook rebuilds the Prompt 2 identity layer directly from the raw WS2 manifest and uses the manually supplied depot-name coordinate seeds as the temporary name-layer geography."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from scripts.ws2_identity_rebuild_v2 import (\n"
            "    SEED_COORDINATES,\n"
            "    load_manifest,\n"
            "    manifest_paths,\n"
            "    load_event_messages,\n"
            "    load_building_catalog,\n"
            "    build_active_depot_snapshot,\n"
            "    build_active_cp_type_snapshot,\n"
            "    build_active_chargepoint_snapshot,\n"
            "    build_active_vehicle_snapshot,\n"
            "    build_vehicle_quarantine_snapshot,\n"
            "    build_active_ev_type_snapshot,\n"
            "    build_site_profile,\n"
            "    build_depot_identity_profile,\n"
            "    build_unassigned_vehicle_quarantine,\n"
            ")\n"
            "project_root = Path.cwd()\n"
            "manifest = load_manifest(project_root)\n"
        ),
        nbf.v4.new_markdown_cell("## Exact Raw Files Loaded"),
        nbf.v4.new_code_cell(
            "loaded_files = {\n"
            + ",\n".join(
                f"    '{pattern}': manifest.loc[manifest['matched_pattern'] == '{pattern}', 'relative_path'].drop_duplicates().tolist()"
                for pattern in EVENT_PATTERNS
            )
            + "\n}\nloaded_files"
        ),
        nbf.v4.new_markdown_cell("## Rebuild Active Depots Live"),
        nbf.v4.new_code_cell(
            "raw_depots = load_event_messages(manifest_paths(manifest, 'depots*.csv'))\n"
            "active_depots = build_active_depot_snapshot(raw_depots)\n"
            "active_depots"
        ),
        nbf.v4.new_markdown_cell("## Depot -> Site Mapping"),
        nbf.v4.new_code_cell(
            "raw_cp_types = load_event_messages(manifest_paths(manifest, 'cptypes*.csv'))\n"
            "raw_chargepoints = load_event_messages(manifest_paths(manifest, 'chargepoints*.csv'))\n"
            "raw_vehicles = load_event_messages(manifest_paths(manifest, 'evehicles*.csv'))\n"
            "raw_ev_types = load_event_messages(manifest_paths(manifest, 'evtypes*.csv'))\n"
            "building_catalog = load_building_catalog(manifest_paths(manifest, 'building_catalog*.csv'))\n"
            "cp_types = build_active_cp_type_snapshot(raw_cp_types)\n"
            "chargepoints = build_active_chargepoint_snapshot(raw_chargepoints, cp_types)\n"
            "vehicles = build_active_vehicle_snapshot(raw_vehicles)\n"
            "vehicle_quarantine = build_vehicle_quarantine_snapshot(raw_vehicles)\n"
            "ev_types = build_active_ev_type_snapshot(raw_ev_types)\n"
            "site_profile = build_site_profile(building_catalog, active_depots)\n"
            "depot_identity = build_depot_identity_profile(active_depots, chargepoints, vehicles, site_profile)\n"
            "depot_identity[['depot_id', 'power_meter_site_id', 'connection_point_kva', 'chargepoint_count', 'vehicle_count_assigned', 'site_role_classification']]"
        ),
        nbf.v4.new_markdown_cell("## Site-Role Classification"),
        nbf.v4.new_code_cell("site_profile"),
        nbf.v4.new_markdown_cell("## NULL-Depot Vehicle Quarantine Summary"),
        nbf.v4.new_code_cell(
            "quarantine, quarantine_summary = build_unassigned_vehicle_quarantine(vehicle_quarantine, ev_types, manifest)\n"
            "quarantine_summary"
        ),
        nbf.v4.new_markdown_cell("## Coordinate Seed Layer"),
        nbf.v4.new_code_cell("pd.DataFrame(SEED_COORDINATES)"),
        nbf.v4.new_markdown_cell("## Explicit Status"),
        nbf.v4.new_code_cell(
            "site_68763 = site_profile.loc[site_profile['site_id'] == 68763]\n"
            "print({\n"
            "    'active_depot_count': len(active_depots),\n"
            "    'site_count': len(site_profile),\n"
            "    'orphan_site_count': int(site_profile['is_orphan_site'].sum()),\n"
            "    'site_68763_looks_auxiliary': bool(site_68763['site_role_classification'].eq('auxiliary_ev_site').any()),\n"
            "})"
        ),
    ]
    nbf.write(nb, notebook_path)


def _series(frame: pd.DataFrame, column_name: str) -> pd.Series:
    if column_name in frame.columns:
        return frame[column_name]
    return pd.Series([pd.NA] * len(frame), index=frame.index, dtype="object")


def _coalesce_strings(frame: pd.DataFrame, *column_names: str) -> pd.Series:
    result = pd.Series([pd.NA] * len(frame), index=frame.index, dtype="string")
    for column_name in column_names:
        if column_name in frame.columns:
            result = result.fillna(frame[column_name].astype("string"))
    return result


def main() -> int:
    project_root = REPO_ROOT
    manifest = load_manifest(project_root)

    raw_depots = load_event_messages(manifest_paths(manifest, "depots*.csv"))
    raw_chargepoints = load_event_messages(manifest_paths(manifest, "chargepoints*.csv"))
    raw_cp_types = load_event_messages(manifest_paths(manifest, "cptypes*.csv"))
    raw_vehicles = load_event_messages(manifest_paths(manifest, "evehicles*.csv"))
    raw_ev_types = load_event_messages(manifest_paths(manifest, "evtypes*.csv"))
    building_catalog = load_building_catalog(manifest_paths(manifest, "building_catalog*.csv"))

    active_depots = build_active_depot_snapshot(raw_depots)
    cp_types = build_active_cp_type_snapshot(raw_cp_types)
    chargepoints = build_active_chargepoint_snapshot(raw_chargepoints, cp_types)
    vehicles = build_active_vehicle_snapshot(raw_vehicles)
    vehicle_quarantine = build_vehicle_quarantine_snapshot(raw_vehicles)
    ev_types = build_active_ev_type_snapshot(raw_ev_types)
    site_profile = build_site_profile(building_catalog, active_depots)
    depot_identity = build_depot_identity_profile(active_depots, chargepoints, vehicles, site_profile)
    quarantine, quarantine_summary = build_unassigned_vehicle_quarantine(vehicle_quarantine, ev_types, manifest)
    summary_tables = load_summary_tables(project_root)

    canonical_dir = project_root / "canonical" / "optimise_prime"
    reports_dir = project_root / "reports"
    notebooks_dir = project_root / "notebooks"
    notebooks_dir.mkdir(exist_ok=True)

    depot_identity_path = canonical_dir / "op_depot_identity_profile_v2.csv"
    site_profile_path = canonical_dir / "op_site_profile_v2.csv"
    quarantine_report_path = reports_dir / "unassigned_vehicle_quarantine_report_v2.md"
    site_role_report_path = reports_dir / "site_role_classification_v2.md"
    notebook_path = notebooks_dir / "02_ws2_identity_rebuild_v2.ipynb"

    depot_identity.to_csv(depot_identity_path, index=False)
    site_profile.to_csv(site_profile_path, index=False)
    write_quarantine_report(quarantine_report_path, quarantine_summary)
    write_site_role_report(site_role_report_path, site_profile)
    write_notebook(notebook_path, manifest, active_depots, depot_identity, site_profile, quarantine_summary)

    summary_payload = {
        "active_depot_count": int(len(active_depots)),
        "site_count": int(len(site_profile)),
        "orphan_site_count": int(site_profile["is_orphan_site"].sum()),
        "site_68763_looks_auxiliary": bool(site_profile.loc[site_profile["site_id"] == 68763, "site_role_classification"].eq("auxiliary_ev_site").any()),
        "null_depot_vehicle_count": int(quarantine["ev_id"].nunique()),
        "summary_tables_loaded": {name: len(frame) for name, frame in summary_tables.items()},
        "outputs": {
            "depot_identity_csv": str(depot_identity_path),
            "site_profile_csv": str(site_profile_path),
            "quarantine_report": str(quarantine_report_path),
            "site_role_report": str(site_role_report_path),
            "notebook": str(notebook_path),
        },
    }
    print(json.dumps(summary_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
