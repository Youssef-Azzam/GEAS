"""Depot identity resolution from raw event-sourced data."""

from __future__ import annotations

from pathlib import Path

import json
import pandas as pd

from src.canonical.common import coerce_bool, coerce_numeric, parse_datetime_utc
from src.config import Config


def extract_active_depots_snapshot(config: Config) -> pd.DataFrame:
    """Extract the latest active depot snapshot from raw event-sourced depots data."""
    root = Path(config.raw_lake_path) / "optimise_prime" / "ws2"
    depot_files = sorted(root.glob("depots_*.csv"))

    if not depot_files:
        return pd.DataFrame(
            columns=[
                "depot_id", "power_meter_id", "connection_point_kva",
                "dno_region", "created_timestamp", "updated_timestamp",
                "is_deleted"
            ]
        )

    all_records = []
    for file_path in depot_files:
        try:
            df = pd.read_csv(file_path, sep=";", usecols=["timestamp", "key", "message"])
            for _, row in df.iterrows():
                try:
                    msg = json.loads(row["message"])
                    msg["_ts"] = row["timestamp"]
                    msg["_key"] = row["key"]
                    all_records.append(msg)
                except:
                    pass
        except:
            pass

    if not all_records:
        return pd.DataFrame(
            columns=[
                "depot_id", "power_meter_id", "connection_point_kva",
                "dno_region", "created_timestamp", "updated_timestamp",
                "is_deleted"
            ]
        )

    df = pd.DataFrame(all_records)

    # Parse timestamps
    df["_ts_parsed"] = parse_datetime_utc(df.get("_ts", pd.Series(dtype="object")))

    # Keep latest per depot_id
    df_sorted = df.sort_values(["id", "_ts_parsed"], ascending=[True, False])
    latest = df_sorted.drop_duplicates(subset=["id"], keep="first").reset_index(drop=True)

    # Build snapshot
    result = pd.DataFrame({
        "depot_id": coerce_numeric(latest.get("id", pd.Series(dtype="object"))).astype("Int64"),
        "power_meter_id": coerce_numeric(latest.get("PowerMeterId", pd.Series(dtype="object"))).astype("Int64"),
        "connection_point_kva": coerce_numeric(latest.get("ConnectionPointKVA", pd.Series(dtype="object"))),
        "dno_region": latest.get("DNORegion", pd.Series(dtype="object")),
        "created_timestamp": parse_datetime_utc(latest.get("CreatedTimestamp", pd.Series(dtype="object"))),
        "updated_timestamp": parse_datetime_utc(latest.get("UpdatedTimestamp", pd.Series(dtype="object"))),
        "is_deleted": coerce_bool(latest.get("IsDeleted", pd.Series(dtype="object"))),
    })

    # Filter for active (non-deleted) depots
    active = result[result["is_deleted"] == False].copy()
    active = active[active["depot_id"].notna()].reset_index(drop=True)

    return active.sort_values("depot_id").reset_index(drop=True)
