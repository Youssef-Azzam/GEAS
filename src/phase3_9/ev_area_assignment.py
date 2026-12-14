"""Authoritative polygon-first demand and EV area assignment.

The Phase 3.9 feeder-cluster assignment can still be useful after an area is
chosen, but it must not be the hard production container for EV or demand
points. This module assigns points against the normalized UKPN secondary
feeding-area polygons first and emits review rows for anything that is not a
clean production assignment.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
from shapely import wkb
from shapely.geometry import Point


REPO_ROOT = Path(__file__).resolve().parents[2]
NORMALIZED_POLYGON_PATH = REPO_ROOT / "data" / "processed" / "ukpn" / "secondary_feeding_areas_normalized.parquet"
ASSIGNMENT_SOURCE = "ukpn_secondary_feeding_area_polygon"
AREA_ID_PREFIX = "phase3_9_secondary_area:"
PRODUCTION_ASSIGNMENT_METHODS = {
    "within_authoritative_polygon",
    "polygon_overlap_smallest_area",
    "boundary_near_candidate",
}


def load_authoritative_secondary_feeding_areas(
    path: Path | str = NORMALIZED_POLYGON_PATH,
) -> gpd.GeoDataFrame:
    """Load normalized UKPN secondary feeding-area polygons in EPSG:27700."""

    polygons = gpd.read_parquet(path)
    if polygons.crs is None:
        polygons = polygons.set_crs("EPSG:27700")
    polygons = polygons.to_crs("EPSG:27700")
    polygons["secondary_area_id"] = polygons["secondary_area_id"].map(normalize_secondary_area_id)
    if "area_m2" not in polygons.columns:
        polygons["area_m2"] = polygons.geometry.area
    return polygons


def normalize_secondary_area_id(value: Any) -> str | None:
    """Return the canonical Phase 3.9 secondary area identifier."""

    if value is None or pd.isna(value):
        return None
    text = str(value)
    if text.startswith(AREA_ID_PREFIX):
        return text
    return f"{AREA_ID_PREFIX}{text}"


def secondary_area_tail(value: Any) -> str | None:
    """Return the LPN/SPN/site tail from a canonical secondary area id."""

    normalized = normalize_secondary_area_id(value)
    if not normalized:
        return None
    return normalized.split(":", 1)[-1]


def points_from_xy_or_geometry(points: pd.DataFrame | gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Build an EPSG:27700 point GeoDataFrame from x/y or WKB geometry."""

    if isinstance(points, gpd.GeoDataFrame):
        gdf = points.copy()
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:27700")
        return gdf.to_crs("EPSG:27700")

    df = points.copy()
    geometries = []
    for row in df.to_dict(orient="records"):
        geom = _geometry_from_value(row.get("geometry"))
        if geom is None or geom.is_empty:
            x = _finite_float(row.get("x"))
            y = _finite_float(row.get("y"))
            geom = Point(x, y) if x is not None and y is not None else None
        geometries.append(geom)
    return gpd.GeoDataFrame(df, geometry=geometries, crs="EPSG:27700")


def assign_points_to_authoritative_polygons(
    points: pd.DataFrame | gpd.GeoDataFrame,
    polygons: gpd.GeoDataFrame | None = None,
    *,
    boundary_near_m: float = 50.0,
    old_secondary_area_col: str = "secondary_area_id",
    demand_point_id_col: str = "demand_point_id",
    source_asset_id_col: str = "source_asset_id",
    demand_type_col: str = "demand_type",
) -> gpd.GeoDataFrame:
    """Assign demand/EV points to authoritative UKPN secondary polygons.

    Production assignment is allowed only for points inside one polygon, inside
    overlapping polygons with the smallest-area polygon chosen, or within
    ``boundary_near_m`` of exactly one polygon boundary. Nearest polygon
    fallback is retained only as review/audit evidence.
    """

    gdf = points_from_xy_or_geometry(points)
    if gdf.empty:
        return _empty_assignment(gdf)
    if polygons is None:
        polygons = load_authoritative_secondary_feeding_areas()
    else:
        polygons = _prepare_polygon_index(polygons)

    work = gdf.copy()
    work["_point_index"] = range(len(work))
    work["old_secondary_area_id"] = work.get(old_secondary_area_col, pd.Series(pd.NA, index=work.index)).map(
        normalize_secondary_area_id
    )

    candidate_cols = [
        "secondary_area_id",
        "ukpn_secondary_site_id",
        "substation_name",
        "primary_feeder_id",
        "licence_area",
        "source_dataset",
        "source_truth_status",
        "area_m2",
        "centroid_x",
        "centroid_y",
        "geometry",
    ]
    candidate_cols = [col for col in candidate_cols if col in polygons.columns]
    polygon_index = polygons[candidate_cols].copy()
    polygon_index["secondary_area_id"] = polygon_index["secondary_area_id"].map(normalize_secondary_area_id)

    joined = gpd.sjoin(
        work,
        polygon_index,
        how="left",
        predicate="within",
        lsuffix="point",
        rsuffix="polygon",
    )
    joined = _ensure_polygon_area_alias(joined)
    inside = joined[joined["secondary_area_id_polygon"].notna()].copy()
    overlap_counts = inside.groupby("_point_index")["secondary_area_id_polygon"].count().to_dict()
    if not inside.empty:
        inside = inside.sort_values(
            ["_point_index", "area_m2", "secondary_area_id_polygon"],
            kind="mergesort",
        ).drop_duplicates("_point_index", keep="first")

    selected_by_index = {int(row["_point_index"]): row for row in inside.to_dict(orient="records")}
    unmatched_indexes = [int(idx) for idx in work["_point_index"].tolist() if int(idx) not in selected_by_index]
    boundary_selected = _boundary_near_candidates(work, polygon_index, unmatched_indexes, boundary_near_m)
    selected_boundary_by_index = {
        int(row["_point_index"]): row for row in boundary_selected.to_dict(orient="records")
    }
    nearest_by_index = _nearest_review_candidates(work, polygon_index, unmatched_indexes)

    rows: list[dict[str, Any]] = []
    for point_row in work.to_dict(orient="records"):
        point_index = int(point_row["_point_index"])
        point = point_row.get("geometry")
        source = dict(point_row)
        chosen = selected_by_index.get(point_index)
        boundary_chosen = selected_boundary_by_index.get(point_index)
        nearest = nearest_by_index.get(point_index, {})

        if chosen is not None:
            overlap_count = int(overlap_counts.get(point_index, 1))
            method = "within_authoritative_polygon" if overlap_count == 1 else "polygon_overlap_smallest_area"
            review_required = overlap_count > 1
            review_reason = "boundary_overlap_review" if review_required else ""
            new_area_id = normalize_secondary_area_id(chosen.get("secondary_area_id_polygon"))
            distance_to_boundary = _distance_to_polygon_boundary(point, chosen.get("index_right"), polygons)
            inside_polygon = True
        elif boundary_chosen is not None:
            overlap_count = 0
            method = "boundary_near_candidate"
            review_required = True
            review_reason = "boundary_near_candidate"
            new_area_id = normalize_secondary_area_id(boundary_chosen.get("secondary_area_id_polygon"))
            distance_to_boundary = _finite_float(boundary_chosen.get("distance_to_polygon_boundary_m"))
            inside_polygon = False
        else:
            overlap_count = 0
            method = "nearest_polygon_fallback_audit_only"
            review_required = True
            review_reason = "outside_all_authoritative_polygons_not_production_assigned"
            new_area_id = None
            distance_to_boundary = _finite_float(nearest.get("distance_to_polygon_boundary_m"))
            inside_polygon = False

        old_area_id = normalize_secondary_area_id(source.get("old_secondary_area_id"))
        production_eligible = method in PRODUCTION_ASSIGNMENT_METHODS and new_area_id is not None
        result = {
            **source,
            "demand_point_id": source.get(demand_point_id_col) or source.get("demand_point_id") or f"point:{point_index}",
            "source_asset_id": source.get(source_asset_id_col) or source.get("source_asset_id"),
            "demand_type": source.get(demand_type_col) or source.get("demand_type"),
            "old_secondary_area_id": old_area_id,
            "new_secondary_area_id": new_area_id,
            "assignment_method": method,
            "assignment_source": ASSIGNMENT_SOURCE,
            "inside_authoritative_polygon": bool(inside_polygon),
            "polygon_overlap_count": int(overlap_count),
            "distance_to_polygon_boundary_m": distance_to_boundary,
            "reassignment_required": bool(new_area_id != old_area_id),
            "production_assignment_eligible": bool(production_eligible),
            "review_required": bool(review_required),
            "review_reason": review_reason,
            "nearest_review_secondary_area_id": normalize_secondary_area_id(nearest.get("secondary_area_id_polygon")),
            "nearest_review_distance_m": _finite_float(nearest.get("distance_to_polygon_boundary_m")),
            "x": _finite_float(source.get("x")) if _finite_float(source.get("x")) is not None else getattr(point, "x", math.nan),
            "y": _finite_float(source.get("y")) if _finite_float(source.get("y")) is not None else getattr(point, "y", math.nan),
        }
        rows.append(result)

    assigned = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:27700")
    return assigned.drop(columns=["_point_index", "index_right"], errors="ignore")


def _prepare_polygon_index(polygons: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    prepared = polygons.copy()
    if "area_geometry" in prepared.columns and "geometry" not in prepared.columns:
        prepared = prepared.rename(columns={"area_geometry": "geometry"}).set_geometry("geometry")
    elif "area_geometry" in prepared.columns and prepared.geometry.name != "area_geometry":
        prepared = prepared.set_geometry("area_geometry").rename_geometry("geometry")
    if prepared.crs is None:
        prepared = prepared.set_crs("EPSG:27700")
    prepared = prepared.to_crs("EPSG:27700")
    if "area_m2" not in prepared.columns:
        prepared["area_m2"] = prepared.geometry.area
    if "secondary_area_id" not in prepared.columns:
        raise ValueError("authoritative polygon table must contain secondary_area_id")
    return prepared


def _boundary_near_candidates(
    work: gpd.GeoDataFrame,
    polygons: gpd.GeoDataFrame,
    unmatched_indexes: list[int],
    boundary_near_m: float,
) -> gpd.GeoDataFrame:
    if not unmatched_indexes:
        return gpd.GeoDataFrame(columns=["_point_index", "geometry"], geometry="geometry", crs=work.crs)
    missing = work[work["_point_index"].isin(unmatched_indexes)].copy()
    buffered = polygons.copy()
    buffered["geometry"] = buffered.geometry.buffer(float(boundary_near_m))
    buffered = gpd.GeoDataFrame(buffered, geometry="geometry", crs=polygons.crs)
    candidates = gpd.sjoin(
        missing,
        buffered,
        how="left",
        predicate="within",
        lsuffix="point",
        rsuffix="polygon",
    )
    candidates = _ensure_polygon_area_alias(candidates)
    candidates = candidates[candidates["secondary_area_id_polygon"].notna()].copy()
    if candidates.empty:
        return candidates
    counts = candidates.groupby("_point_index")["secondary_area_id_polygon"].count()
    exact_one = set(counts[counts == 1].index.tolist())
    candidates = candidates[candidates["_point_index"].isin(exact_one)].copy()
    if candidates.empty:
        return candidates
    candidates["distance_to_polygon_boundary_m"] = candidates.apply(
        lambda row: _distance_to_polygon_boundary(row["geometry"], row.get("index_right"), polygons),
        axis=1,
    )
    return candidates


def _nearest_review_candidates(
    work: gpd.GeoDataFrame,
    polygons: gpd.GeoDataFrame,
    unmatched_indexes: list[int],
) -> dict[int, dict[str, Any]]:
    if not unmatched_indexes:
        return {}
    missing = work[work["_point_index"].isin(unmatched_indexes)].copy()
    nearest = gpd.sjoin_nearest(
        missing,
        polygons,
        how="left",
        distance_col="distance_to_polygon_boundary_m",
        lsuffix="point",
        rsuffix="polygon",
    )
    nearest = _ensure_polygon_area_alias(nearest)
    if nearest.empty:
        return {}
    nearest = nearest.sort_values(
        ["_point_index", "distance_to_polygon_boundary_m", "secondary_area_id_polygon"],
        kind="mergesort",
    ).drop_duplicates("_point_index", keep="first")
    return {int(row["_point_index"]): row for row in nearest.to_dict(orient="records")}


def _ensure_polygon_area_alias(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Normalize GeoPandas suffix behavior when the point side has no area column."""

    if "secondary_area_id_polygon" not in frame and "secondary_area_id" in frame:
        frame = frame.copy()
        frame["secondary_area_id_polygon"] = frame["secondary_area_id"]
    return frame


def _distance_to_polygon_boundary(point: Any, polygon_index: Any, polygons: gpd.GeoDataFrame) -> float:
    if point is None or not hasattr(point, "distance") or polygon_index is None or pd.isna(polygon_index):
        return math.nan
    try:
        polygon = polygons.geometry.iloc[int(polygon_index)]
    except Exception:
        return math.nan
    try:
        return float(point.distance(polygon.boundary))
    except Exception:
        return math.nan


def _geometry_from_value(value: Any):
    if value is None:
        return None
    if hasattr(value, "geom_type"):
        return value
    try:
        return wkb.loads(value)
    except Exception:
        return None


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _empty_assignment(points: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    empty = points.copy()
    for column in [
        "old_secondary_area_id",
        "new_secondary_area_id",
        "assignment_method",
        "assignment_source",
        "inside_authoritative_polygon",
        "polygon_overlap_count",
        "distance_to_polygon_boundary_m",
        "reassignment_required",
        "production_assignment_eligible",
        "review_required",
        "review_reason",
    ]:
        empty[column] = pd.Series(dtype="object")
    return empty
