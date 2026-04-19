from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import nbformat as nbf
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


PROMPT4_WEIGHTS = {
    "distance_score": 0.30,
    "region_score": 0.20,
    "voltage_score": 0.15,
    "capacity_score": 0.20,
    "demand_type_score": 0.15,
}

SECONDARY_MAX_DISTANCE_KM = 8.0
PRIMARY_MAX_DISTANCE_KM = 20.0
REVIEW_CONFIDENCE_THRESHOLD = 0.65
REVIEW_MARGIN_THRESHOLD = 0.10
TOP_K_PER_DEPOT = 25
PRIMARY_MIN_DEPOT_KVA = 1_000.0
PRIMARY_STRONG_DEPOT_KVA = 2_000.0


def normalize_region(value: Any) -> str | None:
    if pd.isna(value):
        return None
    match = re.search(r"(EPN|LPN|SPN)", str(value).upper())
    return match.group(1) if match else None


def parse_numeric_voltage(value: Any) -> float | None:
    if pd.isna(value):
        return None
    if isinstance(value, (int, float, np.number)):
        return float(value)
    match = re.search(r"(\d+(?:\.\d+)?)", str(value))
    return float(match.group(1)) if match else None


def parse_geo_text(value: Any) -> tuple[float | None, float | None]:
    if pd.isna(value):
        return (None, None)
    text = str(value).strip()
    if not text:
        return (None, None)
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 2:
        return (None, None)
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return (None, None)


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    earth_radius_km = 6371.0088
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2.astype(float))
    lon2_rad = np.radians(lon2.astype(float))
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    return 2.0 * earth_radius_km * np.arcsin(np.sqrt(a))


def bounded_similarity(left: Any, right: Any) -> float:
    if pd.isna(left) or pd.isna(right):
        return 0.5
    denominator = max(abs(float(left)), abs(float(right)), 1.0)
    return max(0.0, 1.0 - abs(float(left) - float(right)) / denominator)


def load_prompt4_inputs(project_root: Path) -> dict[str, pd.DataFrame]:
    return {
        "crosswalk": pd.read_csv(project_root / "bridge/depot_identity_crosswalk_final_v2.csv"),
        "secondary_site": ds.dataset(project_root / "canonical/ukpn/ukpn_secondary_site", format="parquet").to_table().to_pandas(),
        "secondary_transformer": ds.dataset(project_root / "canonical/ukpn/ukpn_secondary_transformer", format="parquet").to_table().to_pandas(),
        "primary_site": ds.dataset(project_root / "canonical/ukpn/ukpn_grid_primary_site", format="parquet").to_table().to_pandas(),
        "ltds_transformer_2w": ds.dataset(project_root / "canonical/ukpn/ukpn_ltds_transformer_2w", format="parquet").to_table().to_pandas(),
        "ltds_true_peak": ds.dataset(project_root / "canonical/ukpn/ukpn_ltds_true_peak_demand", format="parquet").to_table().to_pandas(),
    }


def build_secondary_candidates(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    secondary_site = inputs["secondary_site"].copy()
    secondary_transformer = inputs["secondary_transformer"].copy()

    geo_from_geopoint = secondary_site["geopoint"].map(parse_geo_text)
    geo_lat = pd.Series([value[0] for value in geo_from_geopoint], index=secondary_site.index, dtype="Float64")
    geo_lon = pd.Series([value[1] for value in geo_from_geopoint], index=secondary_site.index, dtype="Float64")
    secondary_site["candidate_lat"] = secondary_site["latitude"].astype("Float64")
    secondary_site["candidate_lon"] = secondary_site["longitude"].astype("Float64")
    secondary_site["candidate_lat"] = secondary_site["candidate_lat"].fillna(geo_lat)
    secondary_site["candidate_lon"] = secondary_site["candidate_lon"].fillna(geo_lon)

    transformer_geo = secondary_transformer["geopoint"].map(parse_geo_text)
    secondary_transformer["transformer_lat"] = [value[0] for value in transformer_geo]
    secondary_transformer["transformer_lon"] = [value[1] for value in transformer_geo]

    transformer_rollup = (
        secondary_transformer.groupby("secondarysitefunctionallocation", dropna=False)
        .agg(
            transformer_count=("transformerfunctionallocation", "nunique"),
            total_onan_kva=("onanrating_kva", "sum"),
            max_onan_kva=("onanrating_kva", "max"),
            hv_voltage_kv=("primarywinding", "median"),
            lv_voltage_v=("secondarywinding", "median"),
            transformer_lat=("transformer_lat", "median"),
            transformer_lon=("transformer_lon", "median"),
        )
        .reset_index()
        .rename(columns={"secondarysitefunctionallocation": "candidate_id"})
    )

    site_cols = [
        "functionallocation",
        "dno",
        "substationalias",
        "substationdesign",
        "substationvoltage",
        "numberoftransformers",
        "onanrating_kva",
        "companyarea",
        "localauthority",
        "postcode",
        "candidate_lat",
        "candidate_lon",
        "buildingaddress",
        "primaryfeederfunctionallocation",
    ]
    secondary = secondary_site[site_cols].rename(columns={"functionallocation": "candidate_id"})
    secondary = secondary.merge(transformer_rollup, on="candidate_id", how="left")

    secondary["candidate_class"] = "secondary"
    secondary["candidate_area"] = secondary["dno"].map(normalize_region)
    secondary["candidate_name"] = secondary["substationalias"].fillna(secondary["buildingaddress"]).fillna(secondary["candidate_id"])
    secondary["candidate_voltage_kv"] = secondary["hv_voltage_kv"]
    secondary["candidate_low_voltage_v"] = secondary["lv_voltage_v"]
    secondary["candidate_capacity_kva"] = secondary["total_onan_kva"].fillna(secondary["onanrating_kva"])
    secondary["candidate_capacity_source"] = np.where(
        secondary["total_onan_kva"].notna(),
        "secondary_transformer_rollup",
        np.where(secondary["onanrating_kva"].notna(), "secondary_site_onanrating", "missing"),
    )
    secondary["coord_source"] = np.where(
        secondary["candidate_lat"].notna() & secondary["candidate_lon"].notna(),
        "secondary_site_geopoint_or_latlon",
        np.where(secondary["transformer_lat"].notna() & secondary["transformer_lon"].notna(), "secondary_transformer_geopoint", "missing"),
    )
    secondary.loc[secondary["candidate_lat"].isna(), "candidate_lat"] = secondary["transformer_lat"]
    secondary.loc[secondary["candidate_lon"].isna(), "candidate_lon"] = secondary["transformer_lon"]
    secondary["candidate_geo_text"] = secondary.apply(
        lambda row: f"{row['candidate_lat']:.6f},{row['candidate_lon']:.6f}"
        if pd.notna(row["candidate_lat"]) and pd.notna(row["candidate_lon"])
        else pd.NA,
        axis=1,
    )
    secondary["asset_type"] = "secondary_substation"
    secondary["candidate_voltage_missing"] = secondary["candidate_voltage_kv"].isna()
    secondary["candidate_capacity_missing"] = secondary["candidate_capacity_kva"].isna()
    return secondary[
        [
            "candidate_id",
            "candidate_class",
            "candidate_area",
            "candidate_name",
            "candidate_voltage_kv",
            "candidate_low_voltage_v",
            "candidate_capacity_kva",
            "candidate_capacity_source",
            "candidate_lat",
            "candidate_lon",
            "candidate_geo_text",
            "coord_source",
            "asset_type",
            "postcode",
            "localauthority",
            "companyarea",
            "primaryfeederfunctionallocation",
            "transformer_count",
            "max_onan_kva",
            "candidate_voltage_missing",
            "candidate_capacity_missing",
        ]
    ].drop_duplicates(subset=["candidate_id"]).reset_index(drop=True)


def build_primary_candidates(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    primary_site = inputs["primary_site"].copy()
    ltds_transformer_2w = inputs["ltds_transformer_2w"].copy()
    ltds_true_peak = inputs["ltds_true_peak"].copy()

    geo_from_spatial = primary_site["spatial_coordinates"].map(parse_geo_text)
    primary_site["candidate_lat"] = [value[0] for value in geo_from_spatial]
    primary_site["candidate_lon"] = [value[1] for value in geo_from_spatial]

    transformer_rollup = (
        ltds_transformer_2w.groupby("sitefunctionallocation", dropna=False)
        .agg(
            transformer_rating_kva=("transformer_rating_mva_winter", lambda values: pd.Series(values).dropna().sum() * 1_000.0),
            lv_voltage_kv=("voltage_lv_kv", "median"),
            hv_voltage_kv=("voltage_hv_kv", "median"),
        )
        .reset_index()
        .rename(columns={"sitefunctionallocation": "candidate_id"})
    )
    peak_rollup = (
        ltds_true_peak.groupby("functional_location", dropna=False)
        .agg(
            firm_capacity_kva=("firm_capacity_mw", lambda values: pd.Series(values).dropna().max() * 1_000.0),
            max_true_peak_kw=("maximum_demand_24_25_mw", lambda values: pd.Series(values).dropna().max() * 1_000.0),
        )
        .reset_index()
        .rename(columns={"functional_location": "candidate_id"})
    )

    primary = primary_site.rename(columns={"sitefunctionallocation": "candidate_id"}).merge(
        transformer_rollup,
        on="candidate_id",
        how="left",
    ).merge(
        peak_rollup,
        on="candidate_id",
        how="left",
    )
    primary["candidate_class"] = "primary"
    primary["candidate_area"] = primary["licencearea"].map(normalize_region)
    primary["candidate_name"] = primary["sitename"].fillna(primary["candidate_id"])
    primary["candidate_voltage_kv"] = primary["sitevoltage"].map(parse_numeric_voltage).fillna(primary["lv_voltage_kv"])
    primary["candidate_capacity_kva"] = primary[["firm_capacity_kva", "transformer_rating_kva"]].max(axis=1, skipna=True)
    primary["candidate_capacity_source"] = np.where(
        primary["firm_capacity_kva"].notna(),
        "ltds_true_peak_firm_capacity",
        np.where(primary["transformer_rating_kva"].notna(), "ltds_transformer_rollup", "missing"),
    )
    primary["coord_source"] = np.where(primary["candidate_lat"].notna() & primary["candidate_lon"].notna(), "primary_site_spatial_coordinates", "missing")
    primary["candidate_geo_text"] = primary.apply(
        lambda row: f"{row['candidate_lat']:.6f},{row['candidate_lon']:.6f}"
        if pd.notna(row["candidate_lat"]) and pd.notna(row["candidate_lon"])
        else pd.NA,
        axis=1,
    )
    primary["asset_type"] = primary["sitetype"].fillna("primary_site")
    primary["candidate_voltage_missing"] = primary["candidate_voltage_kv"].isna()
    primary["candidate_capacity_missing"] = primary["candidate_capacity_kva"].isna()
    return primary[
        [
            "candidate_id",
            "candidate_class",
            "candidate_area",
            "candidate_name",
            "candidate_voltage_kv",
            "candidate_capacity_kva",
            "candidate_capacity_source",
            "candidate_lat",
            "candidate_lon",
            "candidate_geo_text",
            "coord_source",
            "asset_type",
            "postcode",
            "towncity",
            "local_authority",
            "transformer_rating_kva",
            "firm_capacity_kva",
            "max_true_peak_kw",
            "candidate_voltage_missing",
            "candidate_capacity_missing",
        ]
    ].drop_duplicates(subset=["candidate_id"]).reset_index(drop=True)


def build_region_prior(lat: float, lon: float, secondary_candidates: pd.DataFrame) -> tuple[dict[str, float], float, int]:
    frame = secondary_candidates[secondary_candidates["candidate_lat"].notna() & secondary_candidates["candidate_lon"].notna()].copy()
    if frame.empty:
        return ({}, 0.0, 0)
    frame["distance_km"] = haversine_km(lat, lon, frame["candidate_lat"].to_numpy(dtype=float), frame["candidate_lon"].to_numpy(dtype=float))
    nearby = pd.DataFrame()
    chosen_radius = 0.0
    for radius, min_count in [(2.0, 50), (5.0, 50), (8.0, 50), (15.0, 20)]:
        sample = frame[frame["distance_km"] <= radius]
        if len(sample) >= min_count:
            nearby = sample
            chosen_radius = radius
            break
    if nearby.empty:
        nearby = frame.nsmallest(100, "distance_km")
        chosen_radius = float(nearby["distance_km"].max()) if not nearby.empty else 0.0
    area_share = nearby["candidate_area"].fillna("UNK").value_counts(normalize=True).to_dict()
    return ({str(key): float(value) for key, value in area_share.items()}, chosen_radius, int(len(nearby)))


def infer_depot_requirement(row: pd.Series) -> float:
    chargepoint_proxy_kva = float(row["total_chargepoint_kw"]) / 0.95 if pd.notna(row["total_chargepoint_kw"]) else math.nan
    candidates = [value for value in [row.get("connection_point_kva"), chargepoint_proxy_kva] if pd.notna(value)]
    return float(max(candidates)) if candidates else math.nan


def distance_score(distance_km: float, candidate_class: str, has_coords: bool) -> float:
    if not has_coords or pd.isna(distance_km):
        return 0.15
    scale = 2.0 if candidate_class == "secondary" else 6.0
    return float(math.exp(-float(distance_km) / scale))


def voltage_score(required_kva: float, candidate_class: str, candidate_voltage_kv: float | None) -> float:
    if pd.isna(required_kva):
        return 0.5
    if candidate_class == "secondary":
        if required_kva <= 300:
            return 1.0
        if required_kva <= 1_000:
            return 0.92
        if required_kva <= 2_000:
            return 0.60
        if required_kva <= 3_000:
            return 0.30
        return 0.05
    if required_kva <= 300:
        return 0.10
    if required_kva <= 1_000:
        return 0.35
    if required_kva <= 2_000:
        return 0.80
    if required_kva <= 5_000:
        return 1.00
    return 1.00


def capacity_score(required_kva: float, candidate_capacity_kva: float | None) -> float:
    if pd.isna(required_kva) or pd.isna(candidate_capacity_kva):
        return 0.40
    ratio = float(candidate_capacity_kva) / max(float(required_kva), 1.0)
    if ratio >= 4.0:
        return 1.0
    if ratio >= 2.0:
        return 0.92
    if ratio >= 1.2:
        return 0.78
    if ratio >= 1.0:
        return 0.60
    if ratio >= 0.8:
        return 0.32
    return 0.0


def demand_type_score(required_kva: float, chargepoint_count: float, candidate_class: str, candidate_capacity_kva: float | None) -> float:
    if pd.isna(required_kva):
        return 0.5
    chargepoint_count = float(chargepoint_count) if pd.notna(chargepoint_count) else 0.0
    if candidate_class == "secondary":
        if required_kva <= 300 and chargepoint_count <= 18:
            return 1.0
        if required_kva <= 1_000 and chargepoint_count <= 30:
            return 0.92
        if required_kva <= 2_000:
            return 0.72
        if pd.notna(candidate_capacity_kva) and float(candidate_capacity_kva) >= 1.4 * float(required_kva):
            return 0.55
        return 0.25
    if required_kva > PRIMARY_STRONG_DEPOT_KVA or chargepoint_count > 30:
        return 1.0
    if required_kva > PRIMARY_MIN_DEPOT_KVA or chargepoint_count > 18:
        return 0.75
    return 0.20


def hard_reject_reason(row: pd.Series) -> str | None:
    if pd.notna(row["distance_km"]):
        if row["candidate_class"] == "secondary" and float(row["distance_km"]) > SECONDARY_MAX_DISTANCE_KM:
            return "absurd_distance_secondary"
        if row["candidate_class"] == "primary" and float(row["distance_km"]) > PRIMARY_MAX_DISTANCE_KM:
            return "absurd_distance_primary"

    required_kva = row["required_kva"]
    capacity_kva = row["candidate_capacity_kva"]

    if pd.notna(required_kva) and row["candidate_class"] == "primary" and float(required_kva) < PRIMARY_MIN_DEPOT_KVA:
        return "primary_asset_not_plausible_for_normal_depot"

    if pd.notna(required_kva) and pd.notna(capacity_kva) and float(capacity_kva) < 0.75 * float(required_kva):
        return "impossible_capacity"

    if row["candidate_class"] == "secondary" and pd.notna(required_kva) and float(required_kva) > PRIMARY_STRONG_DEPOT_KVA:
        if pd.isna(capacity_kva) or float(capacity_kva) < max(3_000.0, 1.2 * float(required_kva)):
            return "secondary_asset_too_small_for_large_hub"

    dominant_area = row["dominant_region"]
    dominant_share = row["dominant_region_share"]
    if dominant_area and pd.notna(row["candidate_area"]) and row["candidate_area"] != dominant_area and dominant_share >= 0.90:
        return "region_outlier_against_local_candidate_field"

    return None


def score_candidates_for_depot(
    depot_row: pd.Series,
    secondary_candidates: pd.DataFrame,
    primary_candidates: pd.DataFrame,
) -> pd.DataFrame:
    required_kva = infer_depot_requirement(depot_row)
    region_prior, prior_radius_km, region_prior_count = build_region_prior(depot_row["lat"], depot_row["lon"], secondary_candidates)
    dominant_region = max(region_prior, key=region_prior.get) if region_prior else None
    dominant_share = float(region_prior.get(dominant_region, 0.0)) if dominant_region else 0.0

    pool = pd.concat([secondary_candidates.copy(), primary_candidates.copy()], ignore_index=True)
    has_coords = pool["candidate_lat"].notna() & pool["candidate_lon"].notna()
    pool["distance_km"] = np.nan
    if has_coords.any():
        pool.loc[has_coords, "distance_km"] = haversine_km(
            float(depot_row["lat"]),
            float(depot_row["lon"]),
            pool.loc[has_coords, "candidate_lat"].to_numpy(dtype=float),
            pool.loc[has_coords, "candidate_lon"].to_numpy(dtype=float),
        )

    pool["depot_name"] = depot_row["depot_name"]
    pool["depot_id"] = depot_row["depot_id"]
    pool["power_meter_site_id"] = depot_row["power_meter_site_id"]
    pool["lat"] = depot_row["lat"]
    pool["lon"] = depot_row["lon"]
    pool["required_kva"] = required_kva
    pool["chargepoint_count"] = depot_row["chargepoint_count"]
    pool["upstream_identity_confidence"] = depot_row["confidence"]
    pool["upstream_review_status"] = depot_row["review_status"]
    pool["dominant_region"] = dominant_region
    pool["dominant_region_share"] = dominant_share
    pool["region_prior_radius_km"] = prior_radius_km
    pool["region_prior_candidate_count"] = region_prior_count
    pool["region_score"] = pool["candidate_area"].map(lambda area: region_prior.get(str(area), 0.0) if area is not None else 0.0)
    zero_region_mask = pool["region_score"] == 0.0
    pool.loc[zero_region_mask, "region_score"] = np.where(
        pool.loc[zero_region_mask, "candidate_area"].notna(),
        0.05,
        0.25,
    )
    pool["distance_score"] = pool.apply(
        lambda row: distance_score(row["distance_km"], row["candidate_class"], pd.notna(row["candidate_lat"]) and pd.notna(row["candidate_lon"])),
        axis=1,
    )
    pool["voltage_score"] = pool.apply(
        lambda row: voltage_score(required_kva, row["candidate_class"], row["candidate_voltage_kv"]),
        axis=1,
    )
    pool["capacity_score"] = pool.apply(
        lambda row: capacity_score(required_kva, row["candidate_capacity_kva"]),
        axis=1,
    )
    pool["demand_type_score"] = pool.apply(
        lambda row: demand_type_score(required_kva, depot_row["chargepoint_count"], row["candidate_class"], row["candidate_capacity_kva"]),
        axis=1,
    )
    pool["weighted_score"] = sum(pool[key] * weight for key, weight in PROMPT4_WEIGHTS.items())

    pool["penalty_missing_coordinates"] = np.where(pool["candidate_lat"].isna() | pool["candidate_lon"].isna(), 0.10, 0.0)
    pool["penalty_inferred_capacity"] = np.where(pool["candidate_capacity_source"].eq("missing"), 0.08, 0.0)
    pool["penalty_missing_voltage"] = np.where(pool["candidate_voltage_missing"], 0.07, 0.0)
    pool["penalty_weak_upstream_identity"] = np.where(
        pool["upstream_review_status"].eq("manual_review"),
        0.08,
        np.where(pool["upstream_identity_confidence"] < 0.80, 0.04, 0.0),
    )
    pool["total_penalty"] = (
        pool["penalty_missing_coordinates"]
        + pool["penalty_inferred_capacity"]
        + pool["penalty_missing_voltage"]
        + pool["penalty_weak_upstream_identity"]
    )
    pool["final_score"] = (pool["weighted_score"] - pool["total_penalty"]).clip(lower=0.0, upper=1.0)
    pool["hard_reject_reason"] = pool.apply(hard_reject_reason, axis=1)
    pool = pool[pool["hard_reject_reason"].isna()].copy()
    pool["candidate_key"] = pool["candidate_class"] + ":" + pool["candidate_id"].astype(str)

    if pool.empty:
        return pool

    pool = pool.sort_values(["final_score", "distance_km"], ascending=[False, True], na_position="last").reset_index(drop=True)
    pool["local_rank"] = np.arange(1, len(pool) + 1)
    top_scores = pool["final_score"].head(2).tolist()
    raw_top_score = float(top_scores[0]) if top_scores else math.nan
    raw_second_score = float(top_scores[1]) if len(top_scores) > 1 else math.nan
    raw_top_margin = raw_top_score - raw_second_score if len(top_scores) > 1 else math.nan
    pool["raw_top_score"] = raw_top_score
    pool["raw_second_score"] = raw_second_score
    pool["raw_top_margin"] = raw_top_margin
    return pool.head(TOP_K_PER_DEPOT).reset_index(drop=True)


def solve_global_candidate_assignment(candidate_rows: pd.DataFrame) -> pd.DataFrame:
    score_pivot = candidate_rows.pivot(index="depot_name", columns="candidate_key", values="final_score").fillna(-1e6)
    score_pivot = score_pivot.loc[sorted(score_pivot.index), sorted(score_pivot.columns)]
    row_ind, col_ind = linear_sum_assignment(-score_pivot.to_numpy())
    return pd.DataFrame(
        {
            "depot_name": score_pivot.index[row_ind],
            "candidate_key": score_pivot.columns[col_ind],
            "assigned_final_score": score_pivot.to_numpy()[row_ind, col_ind],
        }
    )


def build_final_bridge(candidate_rows: pd.DataFrame, assignment: pd.DataFrame, crosswalk: pd.DataFrame) -> pd.DataFrame:
    selected = assignment.merge(candidate_rows, on=["depot_name", "candidate_key"], how="left")
    selected["global_assignment_override"] = selected["local_rank"] > 1
    selected["confidence"] = selected["final_score"].clip(lower=0.0, upper=1.0)
    selected.loc[selected["global_assignment_override"], "confidence"] = (selected["confidence"] - 0.04).clip(lower=0.0)

    selected["review_status"] = "accepted"
    selected.loc[selected["confidence"] < REVIEW_CONFIDENCE_THRESHOLD, "review_status"] = "manual_review"
    selected.loc[selected["raw_top_margin"] < REVIEW_MARGIN_THRESHOLD, "review_status"] = "manual_review"
    selected.loc[selected["upstream_review_status"] == "manual_review", "review_status"] = "manual_review"
    selected.loc[
        selected["candidate_lat"].isna()
        | selected["candidate_lon"].isna()
        | selected["candidate_voltage_missing"]
        | selected["candidate_capacity_missing"],
        "review_status",
    ] = "manual_review"

    notes = []
    for row in selected.to_dict(orient="records"):
        parts = [f"temporary coordinate truth anchored at {row['lat']:.6f},{row['lon']:.6f}"]
        parts.append(f"{row['candidate_class']} candidate {row['candidate_id']} is {row['distance_km']:.3f} km away" if pd.notna(row["distance_km"]) else "candidate distance unavailable")
        if row["candidate_class"] == "secondary":
            parts.append("normal depot preference kept in secondary context")
        else:
            parts.append("primary context retained because depot scale requires stronger upstream context")
        if row["global_assignment_override"]:
            parts.append("global uniqueness pass moved the depot off its local top candidate")
        if row["raw_top_margin"] < REVIEW_MARGIN_THRESHOLD:
            parts.append("top candidate margin is below the manual-review threshold")
        if row["upstream_review_status"] == "manual_review":
            parts.append("upstream depot identity crosswalk is already marked manual_review")
        if row["candidate_area"] and row["region_score"] < 0.5:
            parts.append("candidate licence area is weaker than the local UKPN area prior")
        notes.append("; ".join(parts))
    selected["notes"] = notes

    selected["chosen_ukpn_candidate"] = selected["candidate_key"]
    final_columns = [
        "depot_name",
        "depot_id",
        "power_meter_site_id",
        "lat",
        "lon",
        "chosen_ukpn_candidate",
        "candidate_class",
        "candidate_id",
        "candidate_name",
        "candidate_area",
        "candidate_geo_text",
        "distance_km",
        "candidate_voltage_kv",
        "candidate_capacity_kva",
        "upstream_identity_confidence",
        "upstream_review_status",
        "confidence",
        "review_status",
        "raw_top_margin",
        "local_rank",
        "distance_score",
        "region_score",
        "voltage_score",
        "capacity_score",
        "demand_type_score",
        "total_penalty",
        "notes",
    ]
    return selected[final_columns].sort_values("depot_name").reset_index(drop=True)


def write_prompt4_report(report_path: Path, final_bridge: pd.DataFrame, candidate_rows: pd.DataFrame) -> None:
    lines = [
        "# Phase 3 Bridge Validation Report v2",
        "",
        "This bridge uses the Prompt 3 depot identity crosswalk and the manually supplied depot coordinates as temporary truth. It is a practical, scored depot→UKPN bridge for a representative hybrid twin and not an exact feeder-truth claim.",
        "",
        "## Scoring Weights",
        "",
    ]
    for key, value in PROMPT4_WEIGHTS.items():
        lines.append(f"- `{key}`: `{value:.2f}`")

    lines.extend(
        [
            "",
            "## Final Depot → UKPN Bridge",
            "",
            "| depot_name | depot_id | power_meter_site_id | chosen_ukpn_candidate | confidence | review_status | notes |",
            "|---|---:|---:|---|---:|---|---|",
        ]
    )
    for row in final_bridge.to_dict(orient="records"):
        lines.append(
            f"| {row['depot_name']} | {int(row['depot_id'])} | {int(row['power_meter_site_id'])} | {row['chosen_ukpn_candidate']} | {row['confidence']:.3f} | {row['review_status']} | {row['notes']} |"
        )

    review_rows = final_bridge[final_bridge["review_status"] != "accepted"]
    lines.extend(["", "## Manual Review Queue", ""])
    if review_rows.empty:
        lines.append("- None.")
    else:
        for row in review_rows.to_dict(orient="records"):
            lines.append(
                f"- `{row['depot_name']}` -> `{row['chosen_ukpn_candidate']}` because confidence is `{row['confidence']:.3f}`, top-margin is `{row['raw_top_margin']:.3f}`, and upstream status is `{row['upstream_review_status']}`."
            )

    top_candidates = candidate_rows.sort_values(["depot_name", "final_score"], ascending=[True, False]).groupby("depot_name").head(3)
    lines.extend(["", "## Top-3 Candidate Preview", ""])
    for depot_name, frame in top_candidates.groupby("depot_name", dropna=False):
        preview = ", ".join(
            f"{row.candidate_key} ({row.final_score:.3f}, {row.distance_km:.2f} km)"
            if pd.notna(row.distance_km)
            else f"{row.candidate_key} ({row.final_score:.3f}, distance na)"
            for row in frame.itertuples(index=False)
        )
        lines.append(f"- `{depot_name}`: {preview}")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_prompt4_notebook(notebook_path: Path) -> None:
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        nbf.v4.new_markdown_cell(
            "# Depot to UKPN Bridge v2\n\nThis notebook uses the repaired depot identity crosswalk and the manually anchored depot coordinates as temporary truth to score UKPN candidates."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from scripts.depot_to_ukpn_bridge_v2 import (\n"
            "    load_prompt4_inputs,\n"
            "    build_secondary_candidates,\n"
            "    build_primary_candidates,\n"
            "    score_candidates_for_depot,\n"
            "    solve_global_candidate_assignment,\n"
            "    build_final_bridge,\n"
            ")\n"
            "project_root = Path.cwd()\n"
            "inputs = load_prompt4_inputs(project_root)\n"
            "secondary_candidates = build_secondary_candidates(inputs)\n"
            "primary_candidates = build_primary_candidates(inputs)\n"
            "candidate_rows = pd.concat([\n"
            "    score_candidates_for_depot(row, secondary_candidates, primary_candidates)\n"
            "    for _, row in inputs['crosswalk'].iterrows()\n"
            "], ignore_index=True)\n"
            "assignment = solve_global_candidate_assignment(candidate_rows)\n"
            "final_bridge = build_final_bridge(candidate_rows, assignment, inputs['crosswalk'])\n"
        ),
        nbf.v4.new_markdown_cell("## Scoring Components Per Depot Candidate"),
        nbf.v4.new_code_cell(
            "candidate_rows[['depot_name','candidate_key','candidate_class','distance_km','distance_score','region_score','voltage_score','capacity_score','demand_type_score','total_penalty','final_score','local_rank']].sort_values(['depot_name','final_score'], ascending=[True, False])"
        ),
        nbf.v4.new_markdown_cell("## Top-3 Candidates Per Depot"),
        nbf.v4.new_code_cell(
            "candidate_rows.sort_values(['depot_name','final_score'], ascending=[True, False]).groupby('depot_name').head(3)[['depot_name','candidate_key','distance_km','final_score','raw_top_margin','local_rank']]"
        ),
        nbf.v4.new_markdown_cell("## Top Margin Per Depot"),
        nbf.v4.new_code_cell("final_bridge[['depot_name','chosen_ukpn_candidate','confidence','raw_top_margin','review_status']]"),
        nbf.v4.new_markdown_cell("## Manual Review Cases"),
        nbf.v4.new_code_cell("final_bridge[final_bridge['review_status'] != 'accepted']"),
        nbf.v4.new_markdown_cell("## Final Compact Table"),
        nbf.v4.new_code_cell("final_bridge[['depot_name','depot_id','power_meter_site_id','lat','lon','chosen_ukpn_candidate','confidence','review_status','notes']]"),
    ]
    nbf.write(notebook, notebook_path)


def main() -> int:
    project_root = REPO_ROOT
    inputs = load_prompt4_inputs(project_root)
    secondary_candidates = build_secondary_candidates(inputs)
    primary_candidates = build_primary_candidates(inputs)

    candidate_frames = [
        score_candidates_for_depot(row, secondary_candidates, primary_candidates)
        for _, row in inputs["crosswalk"].iterrows()
    ]
    candidate_rows = pd.concat(candidate_frames, ignore_index=True)
    if candidate_rows.empty:
        raise RuntimeError("Prompt 4 produced no UKPN candidates after hard rejection.")

    assignment = solve_global_candidate_assignment(candidate_rows)
    final_bridge = build_final_bridge(candidate_rows, assignment, inputs["crosswalk"])

    bridge_dir = project_root / "bridge"
    reports_dir = project_root / "reports"
    notebooks_dir = project_root / "notebooks"
    notebooks_dir.mkdir(exist_ok=True)

    candidate_path = bridge_dir / "depot_to_ukpn_candidates_v2.csv"
    final_path = bridge_dir / "depot_to_ukpn_final_v2.csv"
    report_path = reports_dir / "phase3_bridge_validation_v2.md"
    notebook_path = notebooks_dir / "04_depot_to_ukpn_bridge_v2.ipynb"

    candidate_rows.to_csv(candidate_path, index=False)
    final_bridge.to_csv(final_path, index=False)
    write_prompt4_report(report_path, final_bridge, candidate_rows)
    write_prompt4_notebook(notebook_path)

    print(
        json.dumps(
            {
                "candidate_rows": int(len(candidate_rows)),
                "final_rows": int(len(final_bridge)),
                "accepted_count": int((final_bridge["review_status"] == "accepted").sum()),
                "review_count": int((final_bridge["review_status"] != "accepted").sum()),
                "outputs": {
                    "candidate_csv": str(candidate_path),
                    "final_csv": str(final_path),
                    "report": str(report_path),
                    "notebook": str(notebook_path),
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
