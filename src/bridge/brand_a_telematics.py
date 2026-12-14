"""Brand A vehicle position clustering for depot geographic inference."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.canonical.common import parse_datetime_utc
from src.config import Config


def load_brand_a_poslog(config: Config) -> pd.DataFrame:
    """Load Brand A vehicle position log from raw data."""
    root = Path(config.raw_lake_path) / "optimise_prime" / "ws2"
    poslog_files = sorted(root.glob("brand_a_poslog_gp*.csv"))

    if not poslog_files:
        return pd.DataFrame(columns=["ev_id", "ts_utc", "lat", "lon"])

    frames = []
    for file_path in poslog_files:
        try:
            df = pd.read_csv(file_path, sep=";")
            if "ev_id" in df.columns and "latitude" in df.columns and "longitude" in df.columns:
                df = df.rename(columns={"latitude": "lat", "longitude": "lon"})
                if "timestamp" in df.columns:
                    df = df.rename(columns={"timestamp": "ts_utc"})
                df["ts_utc"] = parse_datetime_utc(df["ts_utc"])
                df = df[["ev_id", "ts_utc", "lat", "lon"]][df[["lat", "lon"]].notna().all(axis=1)].copy()
                frames.append(df)
        except Exception:
            pass

    if not frames:
        return pd.DataFrame(columns=["ev_id", "ts_utc", "lat", "lon"])

    return pd.concat(frames, ignore_index=True).sort_values(["ev_id", "ts_utc"]).reset_index(drop=True)


def load_seeded_depot_coordinates(config: Config) -> pd.DataFrame:
    """Load assumed/seeded depot coordinates as fallback when telematics data unavailable."""
    seed_file = Path(config.project_root) / "depot_coordinate_seeds.csv"

    if not seed_file.exists():
        return pd.DataFrame(
            columns=["depot_id", "depot_lat", "depot_lon", "num_vehicles_in_cluster", "nights_observed", "cluster_confidence"]
        )

    df = pd.read_csv(seed_file)
    result = df[[
        "depot_id", "latitude", "longitude"
    ]].copy()
    result = result.rename(columns={"latitude": "depot_lat", "longitude": "depot_lon"})
    result["num_vehicles_in_cluster"] = 0  # Placeholder values for seed data
    result["nights_observed"] = 0
    result["cluster_confidence"] = 0.0  # Low confidence on seeded values

    return result[["depot_id", "depot_lat", "depot_lon", "num_vehicles_in_cluster", "nights_observed", "cluster_confidence"]]


def cluster_depot_home_locations(poslog: pd.DataFrame, vehicle_to_depot: Dict[int, int]) -> pd.DataFrame:
    """Cluster Brand A position data to infer depot home locations."""
    if poslog.empty or not vehicle_to_depot:
        return pd.DataFrame(
            columns=["depot_id", "depot_lat", "depot_lon", "num_vehicles_in_cluster", "nights_observed", "cluster_confidence"]
        )

    poslog = poslog[poslog["ev_id"].isin(vehicle_to_depot.keys())].copy()
    if poslog.empty:
        return pd.DataFrame(
            columns=["depot_id", "depot_lat", "depot_lon", "num_vehicles_in_cluster", "nights_observed", "cluster_confidence"]
        )

    poslog["depot_id"] = poslog["ev_id"].map(vehicle_to_depot)
    poslog["hour"] = poslog["ts_utc"].dt.hour
    poslog["date"] = poslog["ts_utc"].dt.date

    overnight = poslog[(poslog["hour"] >= 22) | (poslog["hour"] < 6)].copy()

    if overnight.empty:
        return pd.DataFrame(
            columns=["depot_id", "depot_lat", "depot_lon", "num_vehicles_in_cluster", "nights_observed", "cluster_confidence"]
        )

    # Simple clustering: group by grid cells and depot
    overnight["grid_lat"] = (overnight["lat"] * 1000).astype(int) / 1000.0
    overnight["grid_lon"] = (overnight["lon"] * 1000).astype(int) / 1000.0

    clusters = []
    for depot_id, depot_group in overnight.groupby("depot_id"):
        for (grid_lat, grid_lon), cell_group in depot_group.groupby(["grid_lat", "grid_lon"]):
            if len(cell_group) >= 3:
                clusters.append({
                    "depot_id": depot_id,
                    "cluster_lat": cell_group["lat"].median(),
                    "cluster_lon": cell_group["lon"].median(),
                    "n_obs": len(cell_group),
                    "n_vehicles": cell_group["ev_id"].nunique(),
                    "n_nights": cell_group[["ev_id", "date"]].drop_duplicates().shape[0],
                })

    if not clusters:
        return pd.DataFrame(
            columns=["depot_id", "depot_lat", "depot_lon", "num_vehicles_in_cluster", "nights_observed", "cluster_confidence"]
        )

    cluster_df = pd.DataFrame(clusters)

    # Aggregate to depot level - take the cluster with most observations
    depot_clusters = (
        cluster_df.sort_values("n_obs", ascending=False)
        .drop_duplicates(subset=["depot_id"], keep="first")
        .reset_index(drop=True)
    )

    depot_clusters = depot_clusters.rename(columns={
        "cluster_lat": "depot_lat",
        "cluster_lon": "depot_lon",
        "n_vehicles": "num_vehicles_in_cluster",
        "n_nights": "nights_observed",
    })[["depot_id", "depot_lat", "depot_lon", "num_vehicles_in_cluster", "nights_observed"]]

    depot_clusters["cluster_confidence"] = np.clip(
        0.5 + 0.2 * np.log1p(depot_clusters["num_vehicles_in_cluster"]) + 0.2 * np.log1p(depot_clusters["nights_observed"] / 10),
        0.0,
        1.0
    )

    return depot_clusters.sort_values("depot_id").reset_index(drop=True)
