"""Geographic-aware scoring for depot-to-UKPN bridge matching."""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute distance in km between two lat/lon points."""
    if pd.isna(lat1) or pd.isna(lon1) or pd.isna(lat2) or pd.isna(lon2):
        return np.nan

    R = 6371  # Earth radius in km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))
    return R * c


def add_geographic_distance(
    depot_features: pd.DataFrame,
    candidates: pd.DataFrame,
    max_distance_km: float = 10.0,
) -> pd.DataFrame:
    """Cross-joins depots with candidates, computes haversine distance."""
    required_depot = {"depot_id", "depot_lat", "depot_lon"}
    required_candidate = {"candidate_id", "candidate_geo_text"}
    missing_depot = sorted(required_depot.difference(depot_features.columns))
    missing_candidate = sorted(required_candidate.difference(candidates.columns))
    if missing_depot or missing_candidate:
        raise ValueError(
            "Missing geographic scoring columns: "
            f"depots={missing_depot or 'none'}, candidates={missing_candidate or 'none'}"
        )

    depot_columns = ["depot_id", "depot_lat", "depot_lon"]
    candidate_columns = ["candidate_id", "candidate_geo_text"]
    if "estimated_required_kva" in depot_features:
        depot_columns.append("estimated_required_kva")
    if "candidate_class" in candidates:
        candidate_columns.append("candidate_class")
    left = depot_features[depot_columns].copy()
    right = candidates[candidate_columns].copy()

    # Parse candidate geo
    coordinates = right["candidate_geo_text"].map(_parse_candidate_point)
    right["cand_lat"] = coordinates.map(lambda item: item[0] if item is not None else np.nan)
    right["cand_lon"] = coordinates.map(lambda item: item[1] if item is not None else np.nan)

    # Cross join
    left["_key"] = 1
    right["_key"] = 1
    frame = left.merge(right, on="_key", how="left").drop(columns="_key")

    # Compute distance
    frame["distance_km"] = frame.apply(
        lambda row: haversine_distance(
            row.get("depot_lat"), row.get("depot_lon"),
            row.get("cand_lat"), row.get("cand_lon")
        ),
        axis=1
    )

    # Score distance: 1.0 at 0 km, decay to 0 at max_distance_km
    frame["distance_score"] = np.where(
        pd.isna(frame["distance_km"]),
        0.3,
        np.clip(1.0 - (frame["distance_km"] / max_distance_km), 0.0, 1.0)
    )

    # Hard filter: reject candidates beyond max distance
    frame.loc[frame["distance_km"] > max_distance_km, "distance_score"] = 0.0
    frame["distance_penalty"] = frame["distance_score"]

    return frame


def _parse_candidate_point(value: object) -> tuple[float, float] | None:
    """Return ``(latitude, longitude)`` from WKT or a simple coordinate pair."""

    text = str(value or "").strip()
    if not text:
        return None
    match = re.fullmatch(
        r"POINT\s*\(\s*([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s*\)",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        longitude, latitude = (float(match.group(1)), float(match.group(2)))
        return latitude, longitude
    match = re.fullmatch(
        r"\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*",
        text,
    )
    if match:
        latitude, longitude = (float(match.group(1)), float(match.group(2)))
        return latitude, longitude
    return None


def add_region_consistency_score(
    frame: pd.DataFrame,
    dno_field: str = "normalized_dno",
    candidate_dno_field: str = "candidate_dno",
) -> pd.DataFrame:
    """Enhance region scoring with penalty for missing coordinates."""
    if "region_score" not in frame.columns:
        frame["region_score"] = 0.5

    # Penalize candidates where depot has no geographic anchor
    no_geo_mask = frame[["depot_lat", "depot_lon"]].isna().any(axis=1)
    frame.loc[no_geo_mask, "region_score"] = frame.loc[no_geo_mask, "region_score"] * 0.8

    return frame
