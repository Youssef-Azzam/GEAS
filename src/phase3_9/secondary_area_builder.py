"""Build Phase 3.9 secondary-area containers from UKPN and OS evidence.

The secondary-area container is the first concrete Phase 3.9 modelling unit.
It is anchored on UKPN secondary postcode/supply-area polygons, filtered to
London/LPN, and enriched with counts from OS UPRN/building/road priors plus
public EV and depot anchors. It does not infer hidden cable truth.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.geometry.base import BaseGeometry

from src.phase3_9.config import Phase39Config


OUTPUT_PARQUET = "secondary_area_containers.parquet"
REPORT_JSON = "secondary_area_container_report.json"
REPORT_MD = "secondary_area_container_report.md"
AREA_ID_COLUMN = "secondary_area_id"


@dataclass(frozen=True)
class SnapshotTarget:
    """Resolved target directory for Phase 3.9 secondary-area outputs."""

    snapshot_id: str
    snapshot_dir: Path


def build_secondary_area_containers(
    config: Phase39Config,
    implementation_root: str | Path,
    graph_snapshot_id: str | None = None,
    snapshot_dir: str | Path | None = None,
) -> gpd.GeoDataFrame:
    """Build and persist London/LPN secondary-area containers.

    Parameters
    ----------
    config:
        Resolved Phase 3.9 config.
    implementation_root:
        Project implementation root. The builder writes to the current Phase
        3.9 latest snapshot under this root unless the config already points
        elsewhere.
    graph_snapshot_id:
        Optional Phase 2 graph snapshot id for depot/public-node context.

    Returns
    -------
    geopandas.GeoDataFrame
        Container table with `area_geometry` as the active geometry.
    """

    implementation_root = Path(implementation_root)
    snapshot = _resolve_snapshot_target(config, implementation_root, snapshot_dir=snapshot_dir)

    london = _load_london_boundary(config)
    area_gdf, filter_metadata = _load_london_secondary_area_polygons(config, london)
    sites = _load_secondary_sites(config)
    transformers = _load_secondary_transformers(config)

    containers = _attach_site_and_transformer_attributes(area_gdf, sites, transformers)
    containers = _attach_spatial_counts(config, containers, graph_snapshot_id)
    containers = _finalize_quality_fields(containers, config)

    out_path = snapshot.snapshot_dir / OUTPUT_PARQUET
    out_path.parent.mkdir(parents=True, exist_ok=True)
    containers.to_parquet(out_path)

    report = _build_report(containers, snapshot, filter_metadata)
    _write_json(snapshot.snapshot_dir / REPORT_JSON, report)
    (snapshot.snapshot_dir / REPORT_MD).write_text(_render_markdown_report(report), encoding="utf-8")

    return containers


def _resolve_snapshot_target(
    config: Phase39Config,
    implementation_root: Path,
    *,
    snapshot_dir: str | Path | None = None,
) -> SnapshotTarget:
    if snapshot_dir:
        resolved = Path(snapshot_dir)
        resolved.mkdir(parents=True, exist_ok=True)
        return SnapshotTarget(
            snapshot_id=resolved.name.removeprefix("snapshot="),
            snapshot_dir=resolved,
        )

    if config.latest_snapshot_path.exists():
        latest = json.loads(config.latest_snapshot_path.read_text(encoding="utf-8"))
        snapshot_dir = Path(latest.get("topology_root", ""))
        snapshot_id = latest.get("phase39_snapshot_id") or latest.get("topology_snapshot_id")
        if snapshot_dir.exists() and snapshot_id:
            return SnapshotTarget(snapshot_id=str(snapshot_id), snapshot_dir=snapshot_dir)

    phase_root = implementation_root / "topology" / "phase3_9"
    snapshots = sorted(path for path in phase_root.glob("snapshot=*") if path.is_dir())
    if snapshots:
        snapshot_dir = snapshots[-1]
        return SnapshotTarget(
            snapshot_id=snapshot_dir.name.removeprefix("snapshot="),
            snapshot_dir=snapshot_dir,
        )

    raise FileNotFoundError(
        "No Phase 3.9 snapshot exists. Run phase3_9_build_london_rnm_lite.py first."
    )


def _load_london_boundary(config: Phase39Config) -> gpd.GeoDataFrame:
    path = config.required_inputs["london_boundary"].path
    london = gpd.read_parquet(path)
    if london.crs is None:
        london = london.set_crs("EPSG:27700")
    return london.to_crs("EPSG:27700")


def _load_london_secondary_area_polygons(
    config: Phase39Config,
    london: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    path = config.required_inputs["ukpn_secondary_postcode_areas"].path
    frames = []
    lpn_rows_seen = 0

    for file_path in _parquet_files(path):
        frame = _read_area_part(file_path)
        if frame.empty:
            continue
        lpn_mask = frame["licence_area"].astype(str).str.upper().eq("LPN")
        lpn_rows_seen += int(lpn_mask.sum())
        if lpn_mask.any():
            frame = frame.loc[lpn_mask].copy()
        frames.append(frame)

    if not frames:
        raise RuntimeError(f"No UKPN secondary-area parquet rows found under {path}")

    raw = pd.concat(frames, ignore_index=True)
    if lpn_rows_seen > 0:
        filter_method = "licence_area_lpn_and_london_boundary_intersection"
    else:
        filter_method = "london_boundary_intersection_no_licence_area_available"

    raw["area_geometry"] = raw["geometry_json"].map(_parse_geojson_geometry)
    raw = raw[raw["area_geometry"].notna()].copy()
    if raw.empty:
        raise RuntimeError("UKPN secondary-area input has no parseable area geometries.")

    gdf = gpd.GeoDataFrame(raw, geometry="area_geometry", crs="EPSG:4326").to_crs("EPSG:27700")
    gdf = gdf[gdf.intersects(london.union_all())].copy()
    gdf["area_geometry"] = gdf.geometry.intersection(london.union_all())
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()

    # One modelling container per UKPN secondary supply area. Duplicate source
    # rows are dissolved non-destructively into the container geometry.
    agg = {
        "licence_area": "first",
        "onan_kva_area": "max",
        "customer_count_area": "max",
        "utilisation_band": "first",
        "demand_headroom": "first",
        "source": "first",
    }
    dissolved = gdf.dissolve(by="secondary_site_id", aggfunc=agg, as_index=False)
    dissolved = dissolved.rename(columns={"geometry": "area_geometry"})
    dissolved = dissolved.set_geometry("area_geometry").to_crs("EPSG:27700")
    dissolved[AREA_ID_COLUMN] = dissolved["secondary_site_id"].map(
        lambda value: f"phase3_9_secondary_area:{value}"
    )
    dissolved["area_centroid_x"] = dissolved.geometry.centroid.x
    dissolved["area_centroid_y"] = dissolved.geometry.centroid.y
    dissolved["area_m2"] = dissolved.geometry.area
    dissolved["area_assignment_method"] = filter_method

    return dissolved, {
        "filter_method": filter_method,
        "lpn_rows_seen": lpn_rows_seen,
        "containers_after_london_intersection": int(len(dissolved)),
        "source_path": str(path),
    }


def _read_area_part(path: Path) -> pd.DataFrame:
    columns = _schema_columns(path)
    data = pd.read_parquet(path, columns=_existing_columns(
        columns,
        [
            "DNO",
            "dno",
            "sitefunctionallocation",
            "sitefunctionallocationclean",
            "ONANRating",
            "onanrating",
            "CustomerCount",
            "customer_count",
            "utilisation band",
            "utilisation_band",
            "demand_headroom",
            "source",
            "Geo Shape",
            "geometry_json",
        ],
    ))
    return pd.DataFrame(
        {
            "licence_area": _coalesce(data, ["DNO", "dno"]).astype(str).str.upper(),
            "secondary_site_id": _coalesce(
                data,
                ["sitefunctionallocation", "sitefunctionallocationclean"],
            ).astype(str),
            "onan_kva_area": _to_numeric(_coalesce(data, ["ONANRating", "onanrating"])),
            "customer_count_area": _to_numeric(_coalesce(data, ["CustomerCount", "customer_count"])),
            "utilisation_band": _coalesce(data, ["utilisation band", "utilisation_band"]),
            "demand_headroom": _coalesce(data, ["demand_headroom"]),
            "source": _coalesce(data, ["source"]),
            "geometry_json": _coalesce(data, ["Geo Shape", "geometry_json"]),
        }
    ).query("secondary_site_id != 'nan' and secondary_site_id != ''")


def _load_secondary_sites(config: Phase39Config) -> pd.DataFrame:
    path = config.required_inputs["ukpn_secondary_sites"].path
    frames = [_read_site_part(file_path) for file_path in _parquet_files(path)]
    if not frames:
        return pd.DataFrame()
    sites = pd.concat(frames, ignore_index=True)
    sites = sites.dropna(subset=["secondary_site_id"]).copy()
    sites = sites.sort_values("secondary_site_id").drop_duplicates("secondary_site_id", keep="first")
    return sites


def _read_site_part(path: Path) -> pd.DataFrame:
    columns = _schema_columns(path)
    data = pd.read_parquet(path, columns=_existing_columns(
        columns,
        [
            "functionallocation",
            "DNO",
            "dno",
            "companyarea",
            "primaryfeeder",
            "primaryfeederfunctionallocation",
            "Latitude",
            "latitude",
            "Longitude",
            "longitude",
            "geopoint",
            "geometry_json",
            "onanrating",
            "CustomerCount",
            "customer_count",
            "Utilisation Band",
            "utilisation_band",
        ],
    ))
    lon, lat = _extract_lon_lat(data)
    x, y = _lon_lat_to_bng(lon, lat)
    return pd.DataFrame(
        {
            "secondary_site_id": _coalesce(data, ["functionallocation"]).astype(str),
            "site_licence_area": _coalesce(data, ["DNO", "dno", "companyarea"]).astype(str).str.upper(),
            "primary_feeder_id": _coalesce(data, ["primaryfeederfunctionallocation", "primaryfeeder"]),
            "secondary_site_x": x,
            "secondary_site_y": y,
            "onan_kva_site": _to_numeric(_coalesce(data, ["onanrating"])),
            "customer_count_site": _to_numeric(_coalesce(data, ["CustomerCount", "customer_count"])),
            "utilisation_band_site": _coalesce(data, ["Utilisation Band", "utilisation_band"]),
        }
    )


def _load_secondary_transformers(config: Phase39Config) -> pd.DataFrame:
    path = config.required_inputs["ukpn_secondary_transformers"].path
    frames = [_read_transformer_part(file_path) for file_path in _parquet_files(path)]
    if not frames:
        return pd.DataFrame(columns=["secondary_site_id", "secondary_transformer_ids", "onan_kva_transformers"])

    trafos = pd.concat(frames, ignore_index=True)
    trafos = trafos.dropna(subset=["secondary_site_id"]).copy()
    trafos["secondary_site_id"] = trafos["secondary_site_id"].astype(str)
    grouped = trafos.groupby("secondary_site_id", dropna=False).agg(
        secondary_transformer_ids=(
            "secondary_transformer_id",
            lambda values: json.dumps(sorted(v for v in set(values.dropna().astype(str)) if v)),
        ),
        secondary_transformer_count=("secondary_transformer_id", "nunique"),
        onan_kva_transformers=("onan_kva", "sum"),
    )
    grouped.loc[grouped["onan_kva_transformers"].eq(0), "onan_kva_transformers"] = pd.NA
    return grouped.reset_index()


def _read_transformer_part(path: Path) -> pd.DataFrame:
    columns = _schema_columns(path)
    data = pd.read_parquet(path, columns=_existing_columns(
        columns,
        [
            "Secondary Site Functional Location",
            "secondarysitefunctionallocation",
            "Transformer Functional Location",
            "transformerfunctionallocation",
            "Onan Rating (kVA)",
            "onanrating",
            "DNO",
            "dno",
        ],
    ))
    return pd.DataFrame(
        {
            "secondary_site_id": _coalesce(
                data,
                ["Secondary Site Functional Location", "secondarysitefunctionallocation"],
            ),
            "secondary_transformer_id": _coalesce(
                data,
                ["Transformer Functional Location", "transformerfunctionallocation"],
            ),
            "onan_kva": _to_numeric(_coalesce(data, ["Onan Rating (kVA)", "onanrating"])),
            "licence_area": _coalesce(data, ["DNO", "dno"]).astype(str).str.upper(),
        }
    )


def _attach_site_and_transformer_attributes(
    areas: gpd.GeoDataFrame,
    sites: pd.DataFrame,
    transformers: pd.DataFrame,
) -> gpd.GeoDataFrame:
    containers = areas.merge(sites, on="secondary_site_id", how="left")
    containers = containers.merge(transformers, on="secondary_site_id", how="left")
    containers["secondary_transformer_ids"] = containers["secondary_transformer_ids"].fillna("[]")
    containers["secondary_transformer_count"] = containers["secondary_transformer_count"].fillna(0).astype(int)
    containers["primary_site_id"] = pd.NA
    containers["primary_feeder_id"] = containers["primary_feeder_id"].where(
        containers["primary_feeder_id"].notna(),
        pd.NA,
    )
    containers["secondary_site_x"] = containers["secondary_site_x"].fillna(containers["area_centroid_x"])
    containers["secondary_site_y"] = containers["secondary_site_y"].fillna(containers["area_centroid_y"])
    containers["onan_kva_total"] = containers["onan_kva_transformers"].combine_first(
        containers["onan_kva_site"]
    ).combine_first(containers["onan_kva_area"])
    containers["onan_kva_source"] = "missing"
    containers.loc[containers["onan_kva_transformers"].notna(), "onan_kva_source"] = "ukpn_secondary_transformers"
    containers.loc[
        containers["onan_kva_transformers"].isna() & containers["onan_kva_site"].notna(),
        "onan_kva_source",
    ] = "ukpn_secondary_sites"
    containers.loc[
        containers["onan_kva_transformers"].isna()
        & containers["onan_kva_site"].isna()
        & containers["onan_kva_area"].notna(),
        "onan_kva_source",
    ] = "ukpn_secondary_postcode_area"

    containers["customer_count"] = containers["customer_count_site"].combine_first(
        containers["customer_count_area"]
    )
    containers["customer_count_source"] = "missing"
    containers.loc[containers["customer_count_site"].notna(), "customer_count_source"] = "ukpn_secondary_sites"
    containers.loc[
        containers["customer_count_site"].isna() & containers["customer_count_area"].notna(),
        "customer_count_source",
    ] = "ukpn_secondary_postcode_area"
    containers["utilisation_band"] = containers["utilisation_band_site"].combine_first(
        containers["utilisation_band"]
    )
    containers["licence_area"] = containers["licence_area"].where(
        containers["licence_area"].notna() & containers["licence_area"].ne(""),
        containers["site_licence_area"],
    )
    return containers.set_geometry("area_geometry").to_crs("EPSG:27700")


def _attach_spatial_counts(
    config: Phase39Config,
    containers: gpd.GeoDataFrame,
    graph_snapshot_id: str | None,
) -> gpd.GeoDataFrame:
    area_index = containers[[AREA_ID_COLUMN, "area_m2", "area_geometry"]].set_geometry("area_geometry")

    count_specs = [
        (
            "building_count",
            "openmap_local_buildings_london",
            "representative_point_within_secondary_area_polygon_smallest_area_tie_break",
        ),
        ("uprn_count", "os_open_uprn_london", "within_secondary_area_polygon_smallest_area_tie_break"),
        ("road_edge_count", "os_open_roads_london", "intersects_secondary_area_polygon"),
    ]
    for count_column, input_key, method in count_specs:
        path = config.required_inputs[input_key].path
        predicate = "intersects" if count_column == "road_edge_count" else "within"
        use_representative_point = count_column == "building_count"
        unique_assets = count_column in {"building_count", "uprn_count"}
        counts = _spatial_counts(
            path,
            area_index,
            predicate,
            use_representative_point=use_representative_point,
            unique_assets=unique_assets,
        )
        containers[count_column] = containers[AREA_ID_COLUMN].map(counts).fillna(0).astype(int)
        containers[f"{count_column}_assignment_method"] = method

    ev_points = _load_public_ev_points(config)
    ev_counts = (
        _count_gdf_by_area(ev_points, area_index, "within", unique_assets=True)
        if not ev_points.empty
        else pd.Series(dtype="int64")
    )
    containers["public_ev_count"] = containers[AREA_ID_COLUMN].map(ev_counts).fillna(0).astype(int)
    containers["public_ev_count_assignment_method"] = (
        "within_secondary_area_polygon_smallest_area_tie_break"
    )

    depot_points = _load_depot_points(config, graph_snapshot_id)
    depot_counts = (
        _count_gdf_by_area(depot_points, area_index, "within", unique_assets=True)
        if not depot_points.empty
        else pd.Series(dtype="int64")
    )
    containers["depot_count"] = containers[AREA_ID_COLUMN].map(depot_counts).fillna(0).astype(int)
    containers["depot_count_assignment_method"] = (
        "within_secondary_area_polygon_smallest_area_tie_break"
        if not depot_points.empty
        else "no_depot_geometry_available"
    )

    water_counts = pd.Series(dtype="int64")
    water_methods: list[str] = []
    for key in ("openmap_local_surface_water_area", "openmap_local_surface_water_line"):
        item = config.optional_inputs.get(key)
        if item and item.path.exists():
            counts = _spatial_counts(item.path, area_index, "intersects")
            water_counts = water_counts.add(counts, fill_value=0)
            water_methods.append(f"{key}:intersects_secondary_area_polygon")
    containers["water_feature_count"] = containers[AREA_ID_COLUMN].map(water_counts).fillna(0).astype(int)
    containers["water_feature_count_assignment_method"] = (
        ";".join(water_methods) if water_methods else "no_water_support_layer_available"
    )
    return containers


def _load_public_ev_points(config: Phase39Config) -> gpd.GeoDataFrame:
    path = config.required_inputs["public_ev_stations"].path
    frames = []
    for file_path in _parquet_files(path):
        columns = _schema_columns(file_path)
        data = pd.read_parquet(file_path, columns=_existing_columns(columns, ["station_id", "latitude", "longitude"]))
        lon = _to_numeric(data.get("longitude", pd.Series(index=data.index, dtype="float64")))
        lat = _to_numeric(data.get("latitude", pd.Series(index=data.index, dtype="float64")))
        frame = pd.DataFrame({"asset_id": data.get("station_id"), "longitude": lon, "latitude": lat})
        frames.append(frame)
    if not frames:
        return gpd.GeoDataFrame(columns=["asset_id", "geometry"], geometry="geometry", crs="EPSG:27700")
    points = pd.concat(frames, ignore_index=True).dropna(subset=["longitude", "latitude"])
    gdf = gpd.GeoDataFrame(
        points,
        geometry=gpd.points_from_xy(points["longitude"], points["latitude"]),
        crs="EPSG:4326",
    )
    return gdf.to_crs("EPSG:27700")


def _load_depot_points(config: Phase39Config, graph_snapshot_id: str | None) -> gpd.GeoDataFrame:
    graph_root = config.project_root / "implementation_root" / "graph" / "ukpn"
    if graph_snapshot_id:
        nodes_path = graph_root / f"snapshot={graph_snapshot_id}" / "nodes.parquet"
    else:
        latest_path = config.required_inputs.get("phase2_graph_latest")
        nodes_path = _graph_nodes_from_latest(latest_path.path if latest_path else graph_root / "latest_snapshot.json")
    if not nodes_path.exists():
        return gpd.GeoDataFrame(columns=["asset_id", "geometry"], geometry="geometry", crs="EPSG:27700")
    data = pd.read_parquet(
        nodes_path,
        columns=["node_id", "node_type", "latitude", "longitude"],
    )
    data = data[data["node_type"].astype(str).eq("depot_anchor")].copy()
    if data.empty:
        return gpd.GeoDataFrame(columns=["asset_id", "geometry"], geometry="geometry", crs="EPSG:27700")
    lon = _to_numeric(data["longitude"])
    lat = _to_numeric(data["latitude"])
    data = data.assign(longitude=lon, latitude=lat).dropna(subset=["longitude", "latitude"])
    if data.empty:
        return gpd.GeoDataFrame(columns=["asset_id", "geometry"], geometry="geometry", crs="EPSG:27700")
    gdf = gpd.GeoDataFrame(
        data.rename(columns={"node_id": "asset_id"}),
        geometry=gpd.points_from_xy(data["longitude"], data["latitude"]),
        crs="EPSG:4326",
    )
    return gdf.to_crs("EPSG:27700")


def _graph_nodes_from_latest(latest_path: Path) -> Path:
    if latest_path.exists():
        latest = json.loads(latest_path.read_text(encoding="utf-8"))
        snapshot_id = latest.get("graph_snapshot_id")
        local = latest_path.parent / f"snapshot={snapshot_id}" / "nodes.parquet"
        if local.exists():
            return local
        graph_root = latest.get("graph_root")
        if graph_root:
            return Path(graph_root) / "nodes.parquet"
    return latest_path.parent / "nodes.parquet"


def _spatial_counts(
    path: Path,
    area_index: gpd.GeoDataFrame,
    predicate: str,
    *,
    use_representative_point: bool = False,
    unique_assets: bool = False,
) -> pd.Series:
    layer = gpd.read_parquet(path, columns=["geometry"])
    if layer.crs is None:
        layer = layer.set_crs("EPSG:27700")
    layer = layer.to_crs(area_index.crs)
    layer = layer[layer.geometry.notna()].copy()
    if use_representative_point:
        layer["geometry"] = layer.geometry.representative_point()
    return _count_gdf_by_area(layer, area_index, predicate, unique_assets=unique_assets)


def _count_gdf_by_area(
    layer: gpd.GeoDataFrame,
    area_index: gpd.GeoDataFrame,
    predicate: str,
    *,
    unique_assets: bool = False,
) -> pd.Series:
    if layer.empty:
        return pd.Series(dtype="int64")
    layer = layer.copy()
    layer["_asset_index"] = range(len(layer))
    joined = gpd.sjoin(
        layer[["_asset_index", "geometry"]],
        area_index[[AREA_ID_COLUMN, "area_m2", "area_geometry"]].set_geometry("area_geometry"),
        predicate=predicate,
        how="inner",
    )
    if joined.empty:
        return pd.Series(dtype="int64")
    if unique_assets:
        joined = joined.sort_values(["_asset_index", "area_m2", AREA_ID_COLUMN]).drop_duplicates(
            "_asset_index",
            keep="first",
        )
    return joined.groupby(AREA_ID_COLUMN).size()


def _finalize_quality_fields(containers: gpd.GeoDataFrame, config: Phase39Config) -> gpd.GeoDataFrame:
    containers["source_class"] = "ukpn_secondary_supply_area_with_os_geospatial_priors"
    containers["truth_status"] = (
        "ukpn_observed_secondary_area_not_observed_underground_cable_truth"
    )
    dense_cfg = _central_dense_config(config)
    containers["secondary_area_boundary_source"] = "ukpn_secondary_postcode_supply_area_polygon_london_clipped"
    containers["near_boundary_asset_count"] = 0
    containers["redacted_site_risk"] = (
        containers["customer_count"].isna()
        | containers["onan_kva_total"].isna()
        | pd.to_numeric(containers["customer_count"], errors="coerce").le(5).fillna(False)
    )
    containers["redacted_or_missing_source"] = (
        containers["customer_count"].isna()
        | containers["onan_kva_total"].isna()
    )
    containers["multi_transformer_site_flag"] = containers["secondary_transformer_count"].fillna(0).astype(int).gt(1)
    containers["transformer_parallel_count"] = containers["secondary_transformer_count"].fillna(0).astype(int).clip(lower=1)
    containers["transformer_rating_source"] = containers["onan_kva_source"].astype(str)
    containers.loc[containers["multi_transformer_site_flag"], "transformer_rating_source"] = (
        "observed_multi_transformer_aggregate"
    )
    containers.loc[containers["onan_kva_total"].isna(), "transformer_rating_source"] = (
        "redacted_or_missing_source"
    )

    area = pd.to_numeric(containers["area_m2"], errors="coerce").replace(0, pd.NA)
    building_density = pd.to_numeric(containers["building_count"], errors="coerce").fillna(0.0) / area
    uprn_density = pd.to_numeric(containers["uprn_count"], errors="coerce").fillna(0.0) / area
    containers["building_density_per_m2"] = building_density.fillna(0.0)
    containers["uprn_density_per_m2"] = uprn_density.fillna(0.0)
    containers["urban_density_class"] = [
        _urban_density_class(bd, ud)
        for bd, ud in zip(containers["building_density_per_m2"], containers["uprn_density_per_m2"])
    ]
    containers["central_london_like"] = (
        containers["building_density_per_m2"].ge(dense_cfg["building_density_threshold"])
        | containers["uprn_density_per_m2"].ge(dense_cfg["uprn_density_threshold"])
        | pd.to_numeric(containers["public_ev_count"], errors="coerce").fillna(0).ge(
            dense_cfg["public_ev_count_threshold"]
        )
    )
    containers["meshed_lv_required_review"] = containers["central_london_like"]
    containers["radial_assumption_validity"] = containers["central_london_like"].map(
        {True: "low_or_review", False: "representative_radial_screening_only"}
    )
    containers["secondary_area_uncertainty_flag"] = (
        containers["redacted_or_missing_source"]
        | containers["multi_transformer_site_flag"]
        | containers["central_london_like"]
    )
    review_reasons: list[str] = []
    scores: list[int] = []

    for row in containers.itertuples(index=False):
        reasons: list[str] = []
        score = 100
        if pd.isna(getattr(row, "onan_kva_total")):
            score -= 25
            reasons.append("missing_transformer_rating")
        if int(getattr(row, "secondary_transformer_count", 0)) == 0:
            score -= 15
            reasons.append("missing_transformer_ids")
        if pd.isna(getattr(row, "customer_count")):
            score -= 10
            reasons.append("missing_customer_count")
        if pd.isna(getattr(row, "secondary_site_x")) or pd.isna(getattr(row, "secondary_site_y")):
            score -= 10
            reasons.append("missing_secondary_site_coordinates")
        if getattr(row, "area_m2", 0) <= 0:
            score -= 30
            reasons.append("invalid_area_geometry")
        if bool(getattr(row, "redacted_site_risk", False)):
            score -= 5
            reasons.append("redacted_or_missing_source")
        if bool(getattr(row, "multi_transformer_site_flag", False)):
            score -= 5
            reasons.append("multi_transformer_site_parallel_equivalent_required")
        if bool(getattr(row, "central_london_like", False)):
            score -= 5
            reasons.append("central_dense_radial_assumption_review")
        review_reasons.append(";".join(reasons))
        scores.append(max(0, min(100, score)))

    containers["review_reason"] = review_reasons
    containers["review_required"] = containers["review_reason"].astype(str).ne("")
    containers["data_quality_score"] = scores

    output_columns = [
        AREA_ID_COLUMN,
        "secondary_site_id",
        "secondary_transformer_ids",
        "secondary_transformer_count",
        "primary_site_id",
        "primary_feeder_id",
        "licence_area",
        "area_geometry",
        "area_centroid_x",
        "area_centroid_y",
        "secondary_site_x",
        "secondary_site_y",
        "onan_kva_total",
        "onan_kva_source",
        "customer_count",
        "customer_count_source",
        "utilisation_band",
        "public_ev_count",
        "depot_count",
        "building_count",
        "uprn_count",
        "road_edge_count",
        "water_feature_count",
        "area_m2",
        "secondary_area_boundary_source",
        "secondary_area_uncertainty_flag",
        "near_boundary_asset_count",
        "redacted_site_risk",
        "redacted_or_missing_source",
        "multi_transformer_site_flag",
        "transformer_parallel_count",
        "transformer_rating_source",
        "building_density_per_m2",
        "uprn_density_per_m2",
        "urban_density_class",
        "central_london_like",
        "meshed_lv_required_review",
        "radial_assumption_validity",
        "data_quality_score",
        "source_class",
        "truth_status",
        "review_required",
        "review_reason",
        "area_assignment_method",
        "public_ev_count_assignment_method",
        "depot_count_assignment_method",
        "building_count_assignment_method",
        "uprn_count_assignment_method",
        "road_edge_count_assignment_method",
        "water_feature_count_assignment_method",
    ]
    return containers[output_columns].set_geometry("area_geometry")


def _central_dense_config(config: Phase39Config) -> dict[str, float]:
    defaults = {
        "uprn_density_threshold": 0.01,
        "building_density_threshold": 0.005,
        "public_ev_count_threshold": 5.0,
    }
    if not config.config_path.exists():
        return defaults
    try:
        import yaml

        loaded = yaml.safe_load(config.config_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return defaults
    raw = loaded.get("central_dense", {}) or {}
    return {
        "uprn_density_threshold": float(raw.get("uprn_density_threshold", defaults["uprn_density_threshold"])),
        "building_density_threshold": float(raw.get("building_density_threshold", defaults["building_density_threshold"])),
        "public_ev_count_threshold": float(raw.get("public_ev_count_threshold", defaults["public_ev_count_threshold"])),
    }


def _urban_density_class(building_density: Any, uprn_density: Any) -> str:
    bd = float(building_density or 0.0)
    ud = float(uprn_density or 0.0)
    if bd >= 0.005 or ud >= 0.01:
        return "central_dense"
    if bd >= 0.0015 or ud >= 0.003:
        return "urban"
    return "suburban_or_low_density"


def _build_report(
    containers: gpd.GeoDataFrame,
    snapshot: SnapshotTarget,
    filter_metadata: dict[str, Any],
) -> dict[str, Any]:
    top_ev = containers.sort_values("public_ev_count", ascending=False).head(20)
    missing_rating = containers[containers["onan_kva_total"].isna()].sort_values(
        ["public_ev_count", "uprn_count"],
        ascending=False,
    ).head(20)

    return {
        "phase": "3.9",
        "artifact": "secondary_area_containers",
        "snapshot_id": snapshot.snapshot_id,
        "snapshot_dir": str(snapshot.snapshot_dir),
        "row_count": int(len(containers)),
        "filter_metadata": filter_metadata,
        "counts": {
            "review_required": int(containers["review_required"].sum()),
            "missing_transformer_rating": int(containers["onan_kva_total"].isna().sum()),
            "redacted_site_risk": int(containers["redacted_site_risk"].sum()),
            "multi_transformer_site_count": int(containers["multi_transformer_site_flag"].sum()),
            "central_london_like_count": int(containers["central_london_like"].sum()),
            "meshed_lv_required_review_count": int(containers["meshed_lv_required_review"].sum()),
            "total_public_ev_count": int(containers["public_ev_count"].sum()),
            "total_depot_count": int(containers["depot_count"].sum()),
            "total_building_count": int(containers["building_count"].sum()),
            "total_uprn_count": int(containers["uprn_count"].sum()),
            "total_road_edge_count": int(containers["road_edge_count"].sum()),
            "total_water_feature_count": int(containers["water_feature_count"].sum()),
        },
        "top_20_by_public_ev_count": _report_rows(top_ev),
        "top_20_by_missing_transformer_rating": _report_rows(missing_rating),
        "assignment_methods": {
            column: sorted(containers[column].dropna().astype(str).unique().tolist())
            for column in containers.columns
            if column.endswith("_assignment_method")
        },
    }


def _report_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    columns = [
        AREA_ID_COLUMN,
        "secondary_site_id",
        "licence_area",
        "public_ev_count",
        "depot_count",
        "building_count",
        "uprn_count",
        "road_edge_count",
        "onan_kva_total",
        "transformer_parallel_count",
        "transformer_rating_source",
        "customer_count",
        "urban_density_class",
        "central_london_like",
        "radial_assumption_validity",
        "data_quality_score",
        "review_required",
        "review_reason",
    ]
    rows = []
    for record in df[columns].to_dict(orient="records"):
        rows.append({key: _json_safe(value) for key, value in record.items()})
    return rows


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 3.9 Secondary Area Container Report",
        "",
        f"Snapshot: `{report['snapshot_id']}`",
        f"Rows: {report['row_count']}",
        f"Filter method: `{report['filter_metadata']['filter_method']}`",
        "",
        "## Counts",
        "",
    ]
    for key, value in report["counts"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Top 20 Areas By Public EV Count", ""])
    lines.extend(_markdown_table(report["top_20_by_public_ev_count"]))
    lines.extend(["", "## Top 20 Areas By Missing Transformer Rating", ""])
    lines.extend(_markdown_table(report["top_20_by_missing_transformer_rating"]))
    lines.extend(["", "## Assignment Methods", ""])
    for key, values in report["assignment_methods"].items():
        lines.append(f"- `{key}`: {', '.join(values)}")
    lines.append("")
    return "\n".join(lines)


def _markdown_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["No rows."]
    columns = list(rows[0].keys())
    table = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        table.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return table


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _parquet_files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(path.glob("*.parquet"))
    return [path] if path.exists() else []


def _schema_columns(path: Path) -> list[str]:
    return pq.read_schema(path).names


def _existing_columns(existing: Iterable[str], requested: Iterable[str]) -> list[str]:
    existing_set = set(existing)
    return [column for column in requested if column in existing_set]


def _coalesce(data: pd.DataFrame, columns: list[str]) -> pd.Series:
    result: pd.Series | None = None
    for column in columns:
        if column in data.columns:
            series = data[column]
            result = series.copy() if result is None else result.combine_first(series)
    if result is None:
        return pd.Series(pd.NA, index=data.index, dtype="object")
    return result


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False), errors="coerce")


def _extract_lon_lat(data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    lat = _to_numeric(_coalesce(data, ["Latitude", "latitude"]))
    lon = _to_numeric(_coalesce(data, ["Longitude", "longitude"]))

    if "geopoint" in data.columns:
        parsed = data["geopoint"].astype(str).str.extract(
            r"(?P<lat>-?\d+(?:\.\d+)?)\s*,\s*(?P<lon>-?\d+(?:\.\d+)?)"
        )
        lat = lat.combine_first(_to_numeric(parsed["lat"]))
        lon = lon.combine_first(_to_numeric(parsed["lon"]))

    if "geometry_json" in data.columns:
        geom_lon_lat = data["geometry_json"].map(_point_lon_lat_from_geojson)
        geom_lon = geom_lon_lat.map(lambda value: value[0] if value else pd.NA)
        geom_lat = geom_lon_lat.map(lambda value: value[1] if value else pd.NA)
        lon = lon.combine_first(_to_numeric(geom_lon))
        lat = lat.combine_first(_to_numeric(geom_lat))

    return lon, lat


def _lon_lat_to_bng(lon: pd.Series, lat: pd.Series) -> tuple[pd.Series, pd.Series]:
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
    mask = lon.notna() & lat.notna()
    x = pd.Series(pd.NA, index=lon.index, dtype="Float64")
    y = pd.Series(pd.NA, index=lat.index, dtype="Float64")
    if mask.any():
        xs, ys = transformer.transform(lon.loc[mask].astype(float).to_numpy(), lat.loc[mask].astype(float).to_numpy())
        x.loc[mask] = xs
        y.loc[mask] = ys
    return x, y


def _parse_geojson_geometry(value: Any) -> BaseGeometry | None:
    if value is None or pd.isna(value):
        return None
    try:
        obj = json.loads(value) if isinstance(value, str) else value
        if isinstance(obj, dict) and obj.get("type") == "Feature":
            obj = obj.get("geometry")
        if isinstance(obj, dict) and "coordinates" in obj:
            return shape(obj)
    except Exception:
        return None
    return None


def _point_lon_lat_from_geojson(value: Any) -> tuple[float, float] | None:
    geometry = _parse_geojson_geometry(value)
    if isinstance(geometry, Point):
        return float(geometry.x), float(geometry.y)
    return None


def _json_safe(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value
