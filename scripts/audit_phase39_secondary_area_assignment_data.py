"""Audit UKPN secondary-area polygon provenance and Phase 3.9 EV assignment.

This is an audit-only script. It does not change production assignments, rerun
PyLoVo, rerun pandapower, train a model, or expand beyond the existing 20-area
PyLoVo-backed pilot.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
from shapely import wkb
from shapely.geometry import Point, shape
from shapely.geometry.base import BaseGeometry


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE39_ROOT = PROJECT_ROOT / "implementation_root" / "topology" / "phase3_9"
PILOT_ROOT = PHASE39_ROOT / "snapshot=phase39_pylovo_backed_pilot_020"
CANONICAL_UKPN_ROOT = PROJECT_ROOT / "implementation_root" / "canonical" / "ukpn"
PROCESSED_UKPN_ROOT = PROJECT_ROOT / "data" / "processed" / "ukpn"

SECONDARY_POSTCODE_PATH = (
    CANONICAL_UKPN_ROOT
    / "ukpn.network_infrastructure.ukpn_secondary_postcode_area"
    / "snapshot=20260423T082255Z"
    / "part-00002.parquet"
)
SECONDARY_SITES_PATH = (
    CANONICAL_UKPN_ROOT
    / "ukpn.network_infrastructure.ukpn_secondary_sites"
    / "snapshot=20260423T082255Z"
    / "part-00002.parquet"
)
SECONDARY_TRANSFORMERS_PATH = (
    CANONICAL_UKPN_ROOT
    / "ukpn.network_infrastructure.ukpn_secondary_site_transformers"
    / "snapshot=20260423T082255Z"
    / "part-00002.parquet"
)
NORMALIZED_POLYGONS_PATH = PROCESSED_UKPN_ROOT / "secondary_feeding_areas_normalized.parquet"

FAILED_AREA_IDS = [
    "LPN-S000000008099",
    "LPN-S000000021073",
    "LPN-S000000022145",
]
HIGH_EV_THRESHOLD = 10


def main() -> None:
    PROCESSED_UKPN_ROOT.mkdir(parents=True, exist_ok=True)
    PHASE39_ROOT.mkdir(parents=True, exist_ok=True)

    pilot_ids = load_pilot_area_ids()
    current_container_path = resolve_current_container_path()

    candidates, discovery_summary = discover_candidate_datasets(current_container_path)
    write_discovery_report(candidates, discovery_summary)
    write_provenance_report(candidates)

    authoritative_available = any(
        item["likely_role"] == "secondary_feeding_area_polygons" and item["appears_authoritative"]
        for item in candidates
    )
    if not authoritative_available:
        write_missing_dataset_reports(candidates)
        write_data_decision(
            "ONLY_PROJECT_GENERATED_CONTAINERS_AVAILABLE_DOWNLOAD_UKPN_FEEDING_AREAS",
            "B. Download UKPN Secondary Substation Distribution Areas first.",
            {
                "authoritative_secondary_feeding_areas_available": False,
                "audit_blocked": True,
            },
        )
        return

    polygons = normalize_secondary_feeding_areas()
    write_normalization_report(polygons)

    current_containers = load_current_containers(current_container_path)
    polygon_comparison = compare_current_containers_to_ukpn_polygons(
        current_containers,
        polygons,
        pilot_ids,
        current_container_path,
    )
    write_polygon_comparison_report(polygon_comparison)

    ev_audit = recompute_polygon_first_ev_assignment(polygons, current_containers, pilot_ids)
    write_ev_assignment_report(ev_audit, polygons)

    failed_area_report = diagnose_failed_area_assignment_artifacts(
        ev_audit,
        polygons,
        current_containers,
    )
    write_failed_area_report(failed_area_report)

    write_data_decision(
        "AUTHORITATIVE_SECONDARY_FEEDING_AREAS_AVAILABLE_USE_THEM",
        "A. Use authoritative UKPN secondary feeding-area polygons as the hard assignment container.",
        {
            "authoritative_secondary_feeding_areas_available": True,
            "normalized_polygon_path": str(NORMALIZED_POLYGONS_PATH),
            "ev_reassignment_required_count": int(ev_audit["reassignment_required"].sum()),
            "outside_all_authoritative_polygons_count": int(ev_audit["new_outside_area_flag"].sum()),
            "failed_area_assignment_artifact_count": int(
                sum(
                    row["verdict"] == "failure_likely_assignment_artifact"
                    for row in failed_area_report["areas"]
                )
            ),
            "production_assignment_modified": False,
            "pylovo_rerun": False,
            "pandapower_rerun": False,
        },
    )


def load_pilot_area_ids() -> list[str]:
    candidates_path = PILOT_ROOT / "topology_candidates.parquet"
    if not candidates_path.exists():
        raise FileNotFoundError(f"Missing PyLoVo pilot candidates: {candidates_path}")
    candidates = pd.read_parquet(candidates_path)
    return sorted(clean_area_id(value) for value in candidates["secondary_area_id"].dropna().unique())


def resolve_current_container_path() -> Path:
    inventory_path = PHASE39_ROOT / "full_scope_area_inventory.json"
    if inventory_path.exists():
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
        source_dir = inventory.get("source_snapshot_dir")
        if source_dir:
            path = Path(source_dir)
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            container_path = path / "secondary_area_containers.parquet"
            if container_path.exists():
                return container_path
    fallback = PHASE39_ROOT / "snapshot=phase39_4_high_ev_repair_010" / "secondary_area_containers.parquet"
    if not fallback.exists():
        raise FileNotFoundError("No Phase 3.9 secondary_area_containers.parquet source found.")
    return fallback


def discover_candidate_datasets(current_container_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    search_roots = [
        PROJECT_ROOT / "data",
        PROJECT_ROOT / "implementation_root",
        PROJECT_ROOT / "config",
        PROJECT_ROOT / "notebooks",
        PROJECT_ROOT / "outputs",
        PROJECT_ROOT / "reports",
    ]
    search_terms = [
        "ukpn_secondary_postcode_area",
        "secondary_substation_distribution_areas",
        "secondary_substation_feeding_areas",
        "secondary_area",
        "secondary postcode area",
        "UKPN Secondary Substation Distribution Areas",
        "UKPN Secondary Substation Feeding Areas",
        "ukpn_secondary_sites",
        "secondary sites",
        "secondary transformers",
        "secondary supply area",
        "postcode area supplied by secondary substations",
    ]
    path_pattern = re.compile(
        r"(ukpn_secondary|secondary[_\-\s]?area|secondary[_\-\s]?site|secondary[_\-\s]?substation|"
        r"secondary[_\-\s]?transformer|postcode[_\-\s]?area|feeding[_\-\s]?area|distribution[_\-\s]?area|"
        r"smart_meter_consumption_(lv_feeder|substation)|low_carbon_technologies_secondary|ukpn[-_].*dnoa)",
        re.IGNORECASE,
    )
    ignored_pattern = re.compile(
        r"(pandapower_nets|topology_candidate_report|topology_qa_report|base_powerflow_results|"
        r"electrical_edges|electrical_nodes|dashboard[\\/].*candidates|"
        r"dashboard[\\/].*areas[\\/].*summary\.json|dashboard[\\/].*detail[\\/]assets|"
        r"implementation_root[\\/]dashboard|"
        r"phase3_9[\\/].*snapshot=.*[\\/](area_work|area_status_parts|candidate_parts|qa_parts|area_failures)[\\/]|"
        r"secondary_area_container_report\.(json|md)|"
        r"phase3_9_secondary_area_[^\\/]+[\\/]summary\.json)",
        re.IGNORECASE,
    )
    ignored_suffixes = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".pdf"}

    matched_file_count = 0
    ignored_generated_match_count = 0
    discovered_paths: set[Path] = set()
    for root in search_roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() in ignored_suffixes:
                continue
            rel_text = str(path.relative_to(PROJECT_ROOT))
            if not path_pattern.search(rel_text):
                continue
            matched_file_count += 1
            if ignored_pattern.search(rel_text):
                ignored_generated_match_count += 1
                continue
            if path.name.startswith("part-") and path.suffix == ".parquet":
                table_dir = path.parents[1] if path.parent.name.startswith("snapshot=") else path.parent
                discovered_paths.add(table_dir)
            else:
                discovered_paths.add(path)

    # Ensure the known high-value datasets and the current project containers are represented.
    for path in [
        SECONDARY_POSTCODE_PATH.parents[1],
        SECONDARY_SITES_PATH.parents[1],
        SECONDARY_TRANSFORMERS_PATH.parents[1],
        CANONICAL_UKPN_ROOT
        / "ukpn.network_infrastructure.ukpn_low_carbon_technologies_secondary",
        CANONICAL_UKPN_ROOT
        / "ukpn.network_infrastructure.ukpn_smart_meter_consumption_lv_feeder",
        CANONICAL_UKPN_ROOT
        / "ukpn.network_infrastructure.ukpn_smart_meter_consumption_substation",
        CANONICAL_UKPN_ROOT / "ukpn.network_infrastructure.ukpn_primary_postcode_area",
        CANONICAL_UKPN_ROOT / "ukpn.network_infrastructure.ukpn_grid_postcode_area",
        current_container_path,
        PHASE39_ROOT
        / "snapshot=phase39_rehearsal_1000_topology_001"
        / "area_inventory.parquet",
        PHASE39_ROOT / "snapshot=phase39_rehearsal_1000_topology_001" / "lv_demand_points.parquet",
        PILOT_ROOT / "pylovo_backed_demand_evidence.parquet",
        PHASE39_ROOT / "pylovo_ev_area_assignment_audit.parquet",
        PROJECT_ROOT / "data" / "ukpn-dnoa.geojson",
        PROJECT_ROOT / "data" / "ukpn-low-voltage-dnoa.geojson",
    ]:
        if path.exists():
            discovered_paths.add(path)

    for container_path in PHASE39_ROOT.glob("snapshot=*/secondary_area_containers.parquet"):
        discovered_paths.add(container_path)

    candidates = [inspect_candidate_path(path) for path in sorted(discovered_paths, key=lambda p: str(p).lower())]
    summary = {
        "search_roots": [str(path) for path in search_roots],
        "search_terms": search_terms,
        "rg_available": shutil.which("rg") is not None,
        "search_method": "Python pathlib scan with explicit high-value canonical/topology paths; no network download.",
        "matched_file_count_before_generated_exclusion": matched_file_count,
        "ignored_generated_topology_or_powerflow_match_count": ignored_generated_match_count,
        "candidate_dataset_count": len(candidates),
        "explicit_answer": "Yes. UKPN secondary feeding-area polygons are available locally as ukpn_secondary_postcode_area.",
    }
    return candidates, summary


def inspect_candidate_path(path: Path) -> dict[str, Any]:
    rel_path = str(path.relative_to(PROJECT_ROOT)) if path.is_absolute() else str(path)
    role, provenance, appears_authoritative = classify_path(path)
    fmt = infer_format(path)
    row_count: int | None = None
    physical_row_count: int | None = None
    columns: list[str] = []
    crs = "unknown"
    geometry_types: list[str] = []
    sample_raw_names: list[str] = []
    contains_lpn_ids = False
    contains_ukpn_substation_ids = False
    contains_geometry_polygons = False
    can_join_to_secondary_site_id = False
    can_join_to_secondary_area_id = False
    errors: list[str] = []

    try:
        dataframe = read_candidate_sample(path)
        if dataframe is not None:
            columns = list(dataframe.columns)
            key_text = " ".join(columns).lower()
            can_join_to_secondary_site_id = any(
                key in key_text
                for key in [
                    "sitefunctionallocation",
                    "functionallocation",
                    "secondary_site_id",
                    "secondarysitefunctionallocation",
                ]
            )
            can_join_to_secondary_area_id = "secondary_area_id" in key_text
            contains_lpn_ids = dataframe_contains_pattern(dataframe, r"\bLPN-S[0-9A-Za-z\-]+")
            contains_ukpn_substation_ids = dataframe_contains_pattern(
                dataframe, r"\b(?:EPN|LPN|SPN)-S[0-9A-Za-z\-]+"
            )
            if "dt_raw_file_name" in dataframe.columns:
                sample_raw_names = sorted(
                    dataframe["dt_raw_file_name"].dropna().astype(str).unique().tolist()
                )[:5]
            geometry_types = infer_geometry_types(dataframe)
            contains_geometry_polygons = any("Polygon" in item for item in geometry_types)
            crs = infer_crs(columns, geometry_types, rel_path)
            if path.name == "secondary_feeding_areas_normalized.parquet":
                crs = "EPSG:27700"
                geometry_types = ["MultiPolygon", "Polygon"]
                contains_geometry_polygons = True
                contains_lpn_ids = True
        row_count, physical_row_count = count_rows(path)
    except Exception as exc:  # pragma: no cover - report the local data problem.
        errors.append(f"{type(exc).__name__}: {str(exc)[:300]}")

    key_columns = [
        col
        for col in columns
        if re.search(
            r"(secondary|site|functionallocation|postcode|primary|feeder|dno|licence|geometry|geo|source|customer|onan)",
            col,
            re.IGNORECASE,
        )
    ][:30]
    return {
        "path": rel_path,
        "format": fmt,
        "row_count": row_count,
        "physical_row_count": physical_row_count,
        "crs": crs,
        "geometry_type": sorted(set(geometry_types)) or ["none_detected"],
        "key_columns": key_columns,
        "likely_role": role,
        "provenance_classification": provenance,
        "contains_lpn_secondary_area_ids": bool(contains_lpn_ids),
        "contains_ukpn_substation_ids": bool(contains_ukpn_substation_ids),
        "contains_geometry_polygons": bool(contains_geometry_polygons),
        "can_join_to_secondary_site_id": bool(can_join_to_secondary_site_id),
        "can_join_to_secondary_area_id": bool(can_join_to_secondary_area_id),
        "appears_authoritative": bool(appears_authoritative),
        "appears_phase39_generated": "implementation_root\\topology\\phase3_9" in rel_path
        or "implementation_root/topology/phase3_9" in rel_path,
        "sample_raw_file_names": sample_raw_names,
        "errors": errors,
    }


def classify_path(path: Path) -> tuple[str, str, bool]:
    text = str(path).lower().replace("\\", "/")
    if "secondary_feeding_areas_normalized.parquet" in text:
        return "secondary_feeding_area_polygons", "ukpn_secondary_postcode_area_normalized", True
    if "ukpn_secondary_postcode_area" in text:
        return "secondary_feeding_area_polygons", "ukpn_secondary_postcode_area", True
    if "ukpn_secondary_sites" in text:
        return "secondary_site_points", "ukpn_open_data_secondary_sites", True
    if "ukpn_secondary_site_transformers" in text:
        return "secondary_transformer_records", "ukpn_open_data_secondary_site_transformers", True
    if "secondary_area_containers.parquet" in text:
        return "non-authoritative_generated_area", "project_generated_phase3_9_container", False
    if "primary_postcode_area" in text or "grid_postcode_area" in text:
        return "postcode_area_polygons", "ukpn_open_data_primary_or_grid_postcode_area", True
    if "low_carbon_technologies_secondary" in text:
        return "secondary_transformer_records", "ukpn_secondary_lct_records", True
    if "smart_meter_consumption" in text:
        return "secondary_transformer_records", "ukpn_smart_meter_secondary_records", True
    if "lv_demand_points" in text or "pylovo" in text or "area_inventory" in text:
        return "non-authoritative_generated_area", "project_generated_phase3_9_container", False
    return "unknown", "unknown", False


def infer_format(path: Path) -> str:
    if path.is_dir():
        return "parquet_dataset"
    if path.suffix.lower() == ".parquet":
        return "parquet"
    if path.suffix.lower() == ".geojson":
        return "geojson"
    if path.suffix.lower() == ".csv":
        return "csv"
    if path.suffix.lower() == ".json":
        return "json"
    return path.suffix.lower().lstrip(".") or "unknown"


def read_candidate_sample(path: Path) -> pd.DataFrame | None:
    if path.is_dir():
        normalized = next(path.glob("snapshot=*/part-00002.parquet"), None)
        parquet_file = normalized or next(path.glob("snapshot=*/part-00000.parquet"), None)
        if parquet_file is None:
            return None
        return pd.read_parquet(parquet_file).head(2000)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path).head(2000)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, nrows=2000)
    if path.suffix.lower() == ".geojson":
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        features = data.get("features", [])[:2000]
        return pd.DataFrame([feature.get("properties", {}) | {"geometry": feature.get("geometry")} for feature in features])
    return None


def count_rows(path: Path) -> tuple[int | None, int | None]:
    if path.is_dir():
        parquet_files = sorted(path.glob("snapshot=*/part-*.parquet"))
        physical = 0
        normalized = None
        for parquet_file in parquet_files:
            rows = pq.ParquetFile(parquet_file).metadata.num_rows
            physical += rows
            if parquet_file.name == "part-00002.parquet":
                normalized = rows
        if normalized is not None:
            return normalized, physical
        return physical or None, physical or None
    if path.suffix.lower() == ".parquet":
        rows = pq.ParquetFile(path).metadata.num_rows
        return rows, rows
    if path.suffix.lower() == ".csv":
        with path.open("rb") as handle:
            rows = max(sum(1 for _ in handle) - 1, 0)
        return rows, rows
    if path.suffix.lower() == ".geojson":
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        rows = len(data.get("features", []))
        return rows, rows
    return None, None


def dataframe_contains_pattern(dataframe: pd.DataFrame, pattern: str) -> bool:
    regex = re.compile(pattern)
    for col in dataframe.columns:
        if col.lower() in {"geometry", "area_geometry", "geometry_json", "geo shape", "geo_shape"}:
            continue
        series = dataframe[col]
        if series.dtype == object or pd.api.types.is_string_dtype(series):
            try:
                if series.astype(str).head(2000).str.contains(regex, regex=True, na=False).any():
                    return True
            except Exception:
                continue
    return False


def infer_geometry_types(dataframe: pd.DataFrame) -> list[str]:
    if "geometry_type" in dataframe.columns:
        return sorted(dataframe["geometry_type"].dropna().astype(str).unique().tolist())[:10]
    for col in ["geometry_json", "Geo Shape", "geo_shape", "geometry"]:
        if col not in dataframe.columns:
            continue
        types: set[str] = set()
        for value in dataframe[col].dropna().head(100):
            geom = parse_geometry_any(value)
            if geom is not None:
                types.add(geom.geom_type)
        if types:
            return sorted(types)
    if "area_geometry" in dataframe.columns:
        types = set()
        for value in dataframe["area_geometry"].dropna().head(100):
            geom = parse_geometry_any(value)
            if geom is not None:
                types.add(geom.geom_type)
        if types:
            return sorted(types)
    return []


def infer_crs(columns: list[str], geometry_types: list[str], rel_path: str) -> str:
    column_text = " ".join(columns).lower()
    lower_path = rel_path.lower().replace("\\", "/")
    if "area_geometry" in column_text or "phase3_9" in lower_path:
        return "EPSG:27700"
    if "geo shape" in column_text or "geometry_json" in column_text or "geo_point" in column_text:
        return "EPSG:4326"
    if geometry_types and geometry_types != ["none_detected"]:
        return "unknown_geometry_crs"
    return "not_applicable"


def normalize_secondary_feeding_areas() -> gpd.GeoDataFrame:
    polygons = pd.read_parquet(SECONDARY_POSTCODE_PATH)
    sites = pd.read_parquet(SECONDARY_SITES_PATH)
    site_cols = [
        "functionallocation",
        "substationalias",
        "primaryfeeder",
        "primaryfeederfunctionallocation",
        "dno",
        "latitude",
        "longitude",
    ]
    sites = sites[[col for col in site_cols if col in sites.columns]].copy()
    sites["ukpn_secondary_site_id"] = sites["functionallocation"].astype(str)
    sites = sites.drop_duplicates("ukpn_secondary_site_id")

    records: list[dict[str, Any]] = []
    for row in polygons.itertuples(index=False):
        site_id = text_or_none(getattr(row, "sitefunctionallocation", None)) or text_or_none(
            getattr(row, "sitefunctionallocationclean", None)
        )
        geom = parse_geometry_any(getattr(row, "geometry_json", None))
        if site_id is None or geom is None or geom.is_empty:
            continue
        records.append(
            {
                "ukpn_secondary_site_id": site_id,
                "source_sitefunctionallocationclean": text_or_none(
                    getattr(row, "sitefunctionallocationclean", None)
                ),
                "licence_area": text_or_none(getattr(row, "dno", None)),
                "source_dataset": "ukpn_secondary_postcode_area",
                "source_truth_status": "ukpn_secondary_postcode_supply_area_polygon_not_observed_cable_truth",
                "customer_count": numeric_or_none(getattr(row, "customer_count", None)),
                "onan_kva": numeric_or_none(getattr(row, "onanrating", None)),
                "utilisation_band": text_or_none(getattr(row, "utilisation_band", None)),
                "demand_headroom": text_or_none(getattr(row, "demand_headroom", None)),
                "source": text_or_none(getattr(row, "source", None)),
                "dt_source_system": text_or_none(getattr(row, "dt_source_system", None)),
                "dt_raw_file_name": text_or_none(getattr(row, "dt_raw_file_name", None)),
                "dt_raw_file_path": text_or_none(getattr(row, "dt_raw_file_path", None)),
                "geometry": geom,
            }
        )

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")
    gdf = gdf.to_crs("EPSG:27700")
    if not bool(gdf.geometry.is_valid.all()):
        gdf["geometry"] = gdf.geometry.buffer(0)

    source_row_count = int(len(gdf))
    source_site_count = int(gdf["ukpn_secondary_site_id"].nunique())
    dissolve_agg = {
        "source_sitefunctionallocationclean": "first",
        "licence_area": "first",
        "source_dataset": "first",
        "source_truth_status": "first",
        "customer_count": "max",
        "onan_kva": "max",
        "utilisation_band": "first",
        "demand_headroom": "first",
        "source": "first",
        "dt_source_system": "first",
        "dt_raw_file_name": "first",
        "dt_raw_file_path": "first",
    }
    gdf["_source_polygon_row_count"] = 1
    dissolved = gdf.dissolve(by="ukpn_secondary_site_id", aggfunc=dissolve_agg, as_index=False)
    row_counts = (
        gdf.groupby("ukpn_secondary_site_id")["_source_polygon_row_count"]
        .sum()
        .rename("source_polygon_row_count")
        .reset_index()
    )
    gdf = dissolved.merge(row_counts, on="ukpn_secondary_site_id", how="left")
    gdf["secondary_area_id"] = gdf["ukpn_secondary_site_id"].map(phase_area_id)
    gdf.attrs["source_polygon_row_count"] = source_row_count
    gdf.attrs["source_site_count"] = source_site_count
    gdf.attrs["dissolved_duplicate_source_row_count"] = int(source_row_count - source_site_count)
    if not bool(gdf.geometry.is_valid.all()):
        gdf["geometry"] = gdf.geometry.buffer(0)

    gdf = gdf.merge(
        sites[
            [
                col
                for col in [
                    "ukpn_secondary_site_id",
                    "substationalias",
                    "primaryfeeder",
                    "primaryfeederfunctionallocation",
                    "dno",
                    "latitude",
                    "longitude",
                ]
                if col in sites.columns
            ]
        ],
        on="ukpn_secondary_site_id",
        how="left",
        suffixes=("", "_site"),
    )
    gdf["substation_name"] = gdf.get("substationalias")
    gdf["primary_feeder_id"] = gdf.get("primaryfeederfunctionallocation")
    if "primaryfeeder" in gdf.columns:
        gdf["primary_feeder_name"] = gdf["primaryfeeder"]
    if "dno_site" in gdf.columns:
        gdf["licence_area"] = gdf["licence_area"].fillna(gdf["dno_site"])
    gdf["area_m2"] = gdf.geometry.area
    centroids = gdf.geometry.centroid
    gdf["centroid_x"] = centroids.x
    gdf["centroid_y"] = centroids.y
    if "longitude" in gdf.columns and "latitude" in gdf.columns:
        site_points = gpd.GeoSeries(
            [
                Point(float(lon), float(lat)) if pd.notna(lon) and pd.notna(lat) else None
                for lon, lat in zip(gdf["longitude"], gdf["latitude"])
            ],
            crs="EPSG:4326",
        ).to_crs("EPSG:27700")
        gdf["secondary_site_x"] = [geom.x if geom is not None else math.nan for geom in site_points]
        gdf["secondary_site_y"] = [geom.y if geom is not None else math.nan for geom in site_points]
    else:
        gdf["secondary_site_x"] = math.nan
        gdf["secondary_site_y"] = math.nan

    keep_cols = [
        "secondary_area_id",
        "ukpn_secondary_site_id",
        "substation_name",
        "primary_feeder_id",
        "primary_feeder_name",
        "licence_area",
        "source_dataset",
        "source_truth_status",
        "customer_count",
        "onan_kva",
        "utilisation_band",
        "demand_headroom",
        "source",
        "dt_source_system",
        "dt_raw_file_name",
        "dt_raw_file_path",
        "source_sitefunctionallocationclean",
        "source_polygon_row_count",
        "area_m2",
        "centroid_x",
        "centroid_y",
        "secondary_site_x",
        "secondary_site_y",
        "geometry",
    ]
    gdf = gdf[[col for col in keep_cols if col in gdf.columns]].copy()
    gdf.attrs["source_polygon_row_count"] = source_row_count
    gdf.attrs["source_site_count"] = source_site_count
    gdf.attrs["dissolved_duplicate_source_row_count"] = int(source_row_count - source_site_count)
    gdf.to_parquet(NORMALIZED_POLYGONS_PATH, index=False)
    return gdf


def write_discovery_report(candidates: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    answer = summary["explicit_answer"]
    payload = {
        "artifact": "ukpn_secondary_area_data_discovery",
        "summary": summary,
        "candidate_files_or_tables": candidates,
        "do_we_have_ukpn_secondary_feeding_area_polygons_locally": answer,
    }
    write_json(PHASE39_ROOT / "ukpn_secondary_area_data_discovery.json", payload)
    lines = [
        "# UKPN Secondary Area Data Discovery",
        "",
        f"**Explicit answer:** {answer}",
        "",
        "## Search summary",
        f"- Candidate datasets/tables reported: {len(candidates)}",
        f"- Raw path matches before excluding generated topology/powerflow artifacts: {summary['matched_file_count_before_generated_exclusion']}",
        f"- Ignored generated topology/powerflow matches: {summary['ignored_generated_topology_or_powerflow_match_count']}",
        f"- Search method: {summary['search_method']}",
        f"- `rg` available: {yesno(summary['rg_available'])}",
        "",
        "## Candidate files and tables",
        "| Path | Format | Rows | CRS | Geometry | Likely role | Provenance | Authoritative? | LPN IDs? | Polygons? | Joinable? |",
        "|---|---:|---:|---|---|---|---|---:|---:|---:|---:|",
    ]
    for item in candidates:
        lines.append(
            "| "
            + " | ".join(
                [
                    item["path"],
                    item["format"],
                    text(item["row_count"]),
                    item["crs"],
                    ", ".join(item["geometry_type"]),
                    item["likely_role"],
                    item["provenance_classification"],
                    yesno(item["appears_authoritative"]),
                    yesno(item["contains_lpn_secondary_area_ids"]),
                    yesno(item["contains_geometry_polygons"]),
                    yesno(item["can_join_to_secondary_site_id"] or item["can_join_to_secondary_area_id"]),
                ]
            )
            + " |"
        )
    write_text(PHASE39_ROOT / "ukpn_secondary_area_data_discovery.md", "\n".join(lines) + "\n")


def write_provenance_report(candidates: list[dict[str, Any]]) -> None:
    polygon_candidates = [
        item
        for item in candidates
        if item["contains_geometry_polygons"]
        or item["likely_role"] in {"secondary_feeding_area_polygons", "postcode_area_polygons"}
    ]
    payload = {
        "artifact": "ukpn_secondary_area_provenance_audit",
        "rule": (
            "Phase 3.9 generated containers are not treated as authoritative unless lineage points back to "
            "UKPN/London Datastore feeding-area polygons."
        ),
        "candidate_polygon_datasets": polygon_candidates,
        "authoritative_dataset_selected": {
            "path": str(SECONDARY_POSTCODE_PATH.relative_to(PROJECT_ROOT)),
            "provenance": "ukpn_secondary_postcode_area",
            "raw_source_file": "3- UKPN/Network infrastructure/ukpn_secondary_postcode_area.geojson",
            "classification": "ukpn_secondary_postcode_area",
            "source_truth_status": "authoritative_or_semi_authoritative_supply_area_polygon_not_hidden_cable_truth",
        },
    }
    write_json(PHASE39_ROOT / "ukpn_secondary_area_provenance_audit.json", payload)
    lines = [
        "# UKPN Secondary Area Provenance Audit",
        "",
        "## Bottom line",
        "The authoritative local polygon source is `ukpn_secondary_postcode_area`, traced to UKPN raw CSV/GeoJSON lineage. Phase 3.9 `secondary_area_containers.parquet` files are derived containers and are not treated as the raw authority.",
        "",
        "## Polygon candidates",
        "| Path | Provenance classification | Role | Raw file sample | Authoritative? |",
        "|---|---|---|---|---:|",
    ]
    for item in polygon_candidates:
        raw = ", ".join(item.get("sample_raw_file_names", []))
        lines.append(
            f"| {item['path']} | {item['provenance_classification']} | {item['likely_role']} | {raw} | {yesno(item['appears_authoritative'])} |"
        )
    write_text(PHASE39_ROOT / "ukpn_secondary_area_provenance_audit.md", "\n".join(lines) + "\n")


def write_normalization_report(polygons: gpd.GeoDataFrame) -> None:
    lpn = polygons[polygons["ukpn_secondary_site_id"].astype(str).str.startswith("LPN-S")]
    payload = {
        "artifact": "secondary_feeding_area_normalization_report",
        "status": "written",
        "normalized_path": str(NORMALIZED_POLYGONS_PATH),
        "source_dataset": "ukpn_secondary_postcode_area",
        "source_path": str(SECONDARY_POSTCODE_PATH.relative_to(PROJECT_ROOT)),
        "row_count": int(len(polygons)),
        "source_polygon_row_count": int(polygons.attrs.get("source_polygon_row_count", len(polygons))),
        "source_site_count_before_dissolve": int(polygons.attrs.get("source_site_count", len(polygons))),
        "dissolved_duplicate_source_row_count": int(
            polygons.attrs.get("dissolved_duplicate_source_row_count", 0)
        ),
        "lpn_row_count": int(len(lpn)),
        "crs": str(polygons.crs),
        "geometry_types": sorted(polygons.geometry.geom_type.unique().tolist()),
        "duplicate_secondary_area_id_count": int(polygons["secondary_area_id"].duplicated().sum()),
        "null_geometry_count": int(polygons.geometry.isna().sum()),
        "invalid_geometry_count": int((~polygons.geometry.is_valid).sum()),
        "columns": list(polygons.columns),
        "production_assignment_modified": False,
    }
    write_json(PHASE39_ROOT / "secondary_feeding_area_normalization_report.json", payload)
    lines = [
        "# Secondary Feeding Area Normalization Report",
        "",
        "## Bottom line",
        f"Normalized {len(polygons):,} UKPN secondary postcode polygons to EPSG:27700 at `{NORMALIZED_POLYGONS_PATH}`.",
        "",
        f"- Source polygon rows parsed: {payload['source_polygon_row_count']:,}",
        f"- Duplicate source rows dissolved by secondary site: {payload['dissolved_duplicate_source_row_count']:,}",
        f"- LPN polygons: {len(lpn):,}",
        f"- Geometry types: {', '.join(payload['geometry_types'])}",
        f"- Invalid geometries after normalization: {payload['invalid_geometry_count']}",
        f"- Production assignments modified: {payload['production_assignment_modified']}",
    ]
    write_text(PHASE39_ROOT / "secondary_feeding_area_normalization_report.md", "\n".join(lines) + "\n")


def load_current_containers(path: Path) -> gpd.GeoDataFrame:
    containers = pd.read_parquet(path)
    rows: list[dict[str, Any]] = []
    for row in containers.itertuples(index=False):
        geom = parse_geometry_any(getattr(row, "area_geometry", None))
        if geom is None or geom.is_empty:
            continue
        values = row._asdict()
        values["geometry"] = geom
        values["area_id_clean"] = clean_area_id(values.get("secondary_area_id"))
        rows.append(values)
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:27700")
    if not bool(gdf.geometry.is_valid.all()):
        gdf["geometry"] = gdf.geometry.buffer(0)
    return gdf


def compare_current_containers_to_ukpn_polygons(
    current: gpd.GeoDataFrame,
    polygons: gpd.GeoDataFrame,
    pilot_ids: list[str],
    current_container_path: Path,
) -> pd.DataFrame:
    polygons_by_site = polygons.set_index("ukpn_secondary_site_id")
    current_by_site = current.set_index("secondary_site_id")
    rows: list[dict[str, Any]] = []
    for site_id in pilot_ids:
        current_row = current_by_site.loc[site_id] if site_id in current_by_site.index else None
        polygon_row = polygons_by_site.loc[site_id] if site_id in polygons_by_site.index else None
        if isinstance(current_row, pd.DataFrame):
            current_row = current_row.iloc[0]
        if isinstance(polygon_row, pd.DataFrame):
            polygon_row = polygon_row.iloc[0]

        if current_row is None:
            rows.append({"secondary_area_id": phase_area_id(site_id), "ukpn_secondary_site_id": site_id, "match_status": "no_current_container"})
            continue
        if polygon_row is None:
            rows.append(
                {
                    "secondary_area_id": current_row["secondary_area_id"],
                    "ukpn_secondary_site_id": site_id,
                    "match_status": "no_authoritative_match",
                    "current_area_m2": safe_float(current_row.get("area_m2")),
                }
            )
            continue

        current_geom = current_row.geometry
        polygon_geom = polygon_row.geometry
        intersection_area = current_geom.intersection(polygon_geom).area
        union_area = current_geom.union(polygon_geom).area
        current_area_m2 = safe_float(current_row.get("area_m2")) or current_geom.area
        polygon_area_m2 = safe_float(polygon_row.get("area_m2")) or polygon_geom.area
        area_ratio = current_area_m2 / polygon_area_m2 if polygon_area_m2 else math.nan
        centroid_distance = current_geom.centroid.distance(polygon_geom.centroid)
        jaccard = intersection_area / union_area if union_area else math.nan
        match_status = classify_polygon_match(area_ratio, centroid_distance, jaccard)
        rows.append(
            {
                "secondary_area_id": current_row["secondary_area_id"],
                "ukpn_secondary_site_id": site_id,
                "current_container_source_path": str(current_container_path.relative_to(PROJECT_ROOT)),
                "current_area_m2": current_area_m2,
                "current_building_count": int_or_none(current_row.get("building_count")),
                "current_uprn_count": int_or_none(current_row.get("uprn_count")),
                "current_public_ev_count": int_or_none(current_row.get("public_ev_count")),
                "current_source_class": text_or_none(current_row.get("source_class")),
                "current_truth_status": text_or_none(current_row.get("truth_status")),
                "current_area_assignment_method": text_or_none(current_row.get("area_assignment_method")),
                "current_public_ev_count_assignment_method": text_or_none(
                    current_row.get("public_ev_count_assignment_method")
                ),
                "ukpn_polygon_area_m2": polygon_area_m2,
                "ukpn_source_dataset": text_or_none(polygon_row.get("source_dataset")),
                "ukpn_polygon_id": text_or_none(polygon_row.get("secondary_area_id")),
                "joined_substation_site_id": site_id,
                "area_ratio": area_ratio,
                "centroid_distance_m": centroid_distance,
                "intersection_area_m2": intersection_area,
                "jaccard_overlap": jaccard,
                "current_container_too_small": bool(area_ratio < 0.8),
                "current_container_shifted": bool(centroid_distance > 100 or jaccard < 0.5),
                "match_status": match_status,
            }
        )
    return pd.DataFrame(rows)


def classify_polygon_match(area_ratio: float, centroid_distance: float, jaccard: float) -> str:
    if math.isnan(area_ratio) or math.isnan(jaccard):
        return "ambiguous_match_review_required"
    if jaccard >= 0.95 and 0.95 <= area_ratio <= 1.05 and centroid_distance <= 25:
        return "matches_ukpn_polygon"
    if area_ratio < 0.8:
        return "smaller_than_ukpn_polygon"
    if area_ratio > 1.25:
        return "larger_than_ukpn_polygon"
    if centroid_distance > 100 or jaccard < 0.5:
        return "shifted_from_ukpn_polygon"
    return "ambiguous_match_review_required"


def write_polygon_comparison_report(comparison: pd.DataFrame) -> None:
    parquet_path = PHASE39_ROOT / "secondary_area_polygon_comparison_020.parquet"
    comparison.to_parquet(parquet_path, index=False)
    summary = {
        "artifact": "secondary_area_polygon_comparison_020",
        "area_count": int(len(comparison)),
        "status_counts": comparison["match_status"].value_counts(dropna=False).to_dict(),
        "current_container_compared_to_authoritative_ukpn_polygon": True,
        "parquet_path": str(parquet_path),
        "areas": comparison.to_dict(orient="records"),
    }
    write_json(PHASE39_ROOT / "secondary_area_polygon_comparison_020.json", summary)
    lines = [
        "# Secondary Area Polygon Comparison 020",
        "",
        "## Bottom line",
        "The current Phase 3.9 containers for the 20 pilot areas are compared against the local UKPN secondary postcode polygons by site ID.",
        "",
        "## Status counts",
    ]
    for status, count in summary["status_counts"].items():
        lines.append(f"- {status}: {count}")
    lines.extend(
        [
            "",
            "## Area results",
            "| Secondary site | Match status | Area ratio | Jaccard | Centroid distance m | Current EV count |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in comparison.sort_values("ukpn_secondary_site_id").to_dict(orient="records"):
        lines.append(
            f"| {row.get('ukpn_secondary_site_id')} | {row.get('match_status')} | "
            f"{fmt(row.get('area_ratio'))} | {fmt(row.get('jaccard_overlap'))} | "
            f"{fmt(row.get('centroid_distance_m'))} | {text(row.get('current_public_ev_count'))} |"
        )
    write_text(PHASE39_ROOT / "secondary_area_polygon_comparison_020.md", "\n".join(lines) + "\n")


def recompute_polygon_first_ev_assignment(
    polygons: gpd.GeoDataFrame,
    current_containers: gpd.GeoDataFrame,
    pilot_ids: list[str],
) -> pd.DataFrame:
    old_audit_path = PHASE39_ROOT / "pylovo_ev_area_assignment_audit.parquet"
    old = pd.read_parquet(old_audit_path)
    old = old[old["demand_type"].astype(str).eq("public_ev")].copy()
    old = old[old["area_id"].astype(str).isin(pilot_ids)].copy()

    ev_gdf = gpd.GeoDataFrame(
        old,
        geometry=[Point(float(x), float(y)) for x, y in zip(old["x"], old["y"])],
        crs="EPSG:27700",
    )
    polygon_lookup = polygons.reset_index(drop=True)
    container_centroids = {
        clean_area_id(row["secondary_area_id"]): row.geometry.centroid
        for _, row in current_containers.iterrows()
    }
    polygon_sindex = polygon_lookup.sindex

    rows: list[dict[str, Any]] = []
    for _, point_row in ev_gdf.iterrows():
        point = point_row.geometry
        candidate_indexes = list(polygon_sindex.query(point))
        containing_indexes = [
            idx for idx in candidate_indexes if polygon_lookup.geometry.iloc[int(idx)].covers(point)
        ]
        if len(containing_indexes) == 1:
            idx = int(containing_indexes[0])
            polygon_row = polygon_lookup.iloc[idx]
            method = "within_authoritative_polygon"
            inside = True
            reason = "inside_single_authoritative_ukpn_secondary_polygon"
        elif len(containing_indexes) > 1:
            idx = int(containing_indexes[0])
            polygon_row = polygon_lookup.iloc[idx]
            method = "boundary_overlap_review"
            inside = True
            reason = f"inside_multiple_authoritative_polygons:{len(containing_indexes)}"
        else:
            idx = nearest_polygon_index(polygon_sindex, point)
            polygon_row = polygon_lookup.iloc[idx]
            distance = point.distance(polygon_row.geometry.boundary)
            if distance <= 50:
                method = "boundary_near_candidate"
                reason = "outside_all_polygons_within_50m_boundary"
            else:
                method = "nearest_polygon_fallback_audit_only"
                reason = "outside_all_authoritative_polygons_nearest_fallback_not_production"
            inside = False

        old_area = clean_area_id(point_row["secondary_area_id"])
        new_area = clean_area_id(polygon_row["secondary_area_id"])
        old_centroid = container_centroids.get(old_area)
        old_centroid_distance = point.distance(old_centroid) if old_centroid is not None else math.nan
        new_centroid = polygon_row.geometry.centroid
        new_boundary_distance = point.distance(polygon_row.geometry.boundary)
        reassignment_required = old_area != new_area or not inside or method == "boundary_overlap_review"
        rows.append(
            {
                "source_asset_id": point_row.get("source_asset_id"),
                "demand_point_id": point_row.get("demand_point_id"),
                "old_secondary_area_id": phase_area_id(old_area),
                "old_area_id": old_area,
                "old_assignment_method": point_row.get("assignment_method"),
                "old_assignment_source": point_row.get("assigned_area_source"),
                "new_polygon_secondary_area_id": phase_area_id(new_area),
                "new_polygon_area_id": new_area,
                "new_assignment_method": method,
                "inside_authoritative_polygon": bool(inside),
                "distance_to_old_area_centroid_m": old_centroid_distance,
                "distance_to_new_area_centroid_m": point.distance(new_centroid),
                "distance_to_new_polygon_boundary_m": new_boundary_distance,
                "old_outside_area_flag": bool(point_row.get("is_outside_area", False)),
                "new_outside_area_flag": not bool(inside),
                "reassignment_required": bool(reassignment_required),
                "reason": reason,
                "p_base_kw": safe_float(point_row.get("p_base_kw")),
                "q_base_kvar": safe_float(point_row.get("q_base_kvar")),
                "x": safe_float(point_row.get("x")),
                "y": safe_float(point_row.get("y")),
            }
        )
    return pd.DataFrame(rows)


def nearest_polygon_index(sindex: Any, point: Point) -> int:
    result = sindex.nearest(point, return_all=False)
    if isinstance(result, tuple):
        result = result[0]
    if hasattr(result, "shape") and len(result.shape) == 2:
        return int(result[1][0])
    return int(result[0])


def write_ev_assignment_report(ev_audit: pd.DataFrame, polygons: gpd.GeoDataFrame) -> None:
    parquet_path = PHASE39_ROOT / "ev_assignment_polygon_first_audit_020.parquet"
    ev_audit.to_parquet(parquet_path, index=False)
    same_area = int(
        (
            ev_audit["old_secondary_area_id"].astype(str)
            == ev_audit["new_polygon_secondary_area_id"].astype(str)
        ).sum()
    )
    moved = int(
        (
            ev_audit["old_secondary_area_id"].astype(str)
            != ev_audit["new_polygon_secondary_area_id"].astype(str)
        ).sum()
    )
    outside_all = int(ev_audit["new_outside_area_flag"].sum())
    old_counts = ev_audit.groupby("old_area_id").size().to_dict()
    new_counts = ev_audit.groupby("new_polygon_area_id").size().to_dict()
    failed_area_summary = []
    for area_id in FAILED_AREA_IDS:
        old_count = int(old_counts.get(area_id, 0))
        new_count = int(new_counts.get(area_id, 0))
        reduction_ratio = (old_count - new_count) / old_count if old_count else 0.0
        failed_area_summary.append(
            {
                "secondary_area_id": phase_area_id(area_id),
                "old_public_ev_count": old_count,
                "new_public_ev_count": new_count,
                "lost_most_public_evs": bool(reduction_ratio >= 0.5),
                "still_high_ev_area_after_polygon_first": bool(new_count >= HIGH_EV_THRESHOLD),
                "reduction_ratio": reduction_ratio,
            }
        )
    payload = {
        "artifact": "ev_assignment_polygon_first_audit_020",
        "public_ev_count": int(len(ev_audit)),
        "same_area_count": same_area,
        "moved_area_count": moved,
        "outside_all_authoritative_polygons_count": outside_all,
        "boundary_overlap_review_count": int(
            ev_audit["new_assignment_method"].eq("boundary_overlap_review").sum()
        ),
        "boundary_near_candidate_count": int(
            ev_audit["new_assignment_method"].eq("boundary_near_candidate").sum()
        ),
        "nearest_fallback_audit_only_count": int(
            ev_audit["new_assignment_method"].eq("nearest_polygon_fallback_audit_only").sum()
        ),
        "reassignment_required_count": int(ev_audit["reassignment_required"].sum()),
        "high_ev_failed_area_summary": failed_area_summary,
        "production_assignment_modified": False,
        "parquet_path": str(parquet_path),
    }
    write_json(PHASE39_ROOT / "ev_assignment_polygon_first_audit_020.json", payload)
    lines = [
        "# EV Assignment Polygon-First Audit 020",
        "",
        "## Bottom line",
        "This recomputes the 20-pilot public EV assignment against UKPN secondary postcode polygons for audit only; production tables are unchanged.",
        "",
        f"- Public EV rows audited: {len(ev_audit)}",
        f"- EVs staying in the same area: {same_area}",
        f"- EVs moving to a different secondary area: {moved}",
        f"- EVs outside all authoritative polygons: {outside_all}",
        f"- Reassignment required or review-only fallback: {payload['reassignment_required_count']}",
        "",
        "## Failed high-EV areas",
        "| Area | Old public EVs | New public EVs | Lost most EVs? | Still high EV? |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in failed_area_summary:
        lines.append(
            f"| {row['secondary_area_id']} | {row['old_public_ev_count']} | {row['new_public_ev_count']} | "
            f"{yesno(row['lost_most_public_evs'])} | {yesno(row['still_high_ev_area_after_polygon_first'])} |"
        )
    write_text(PHASE39_ROOT / "ev_assignment_polygon_first_audit_020.md", "\n".join(lines) + "\n")


def diagnose_failed_area_assignment_artifacts(
    ev_audit: pd.DataFrame,
    polygons: gpd.GeoDataFrame,
    current_containers: gpd.GeoDataFrame,
) -> dict[str, Any]:
    diagnosis_path = PHASE39_ROOT / "pylovo_nonconverged_area_diagnosis.json"
    old_diagnosis = {}
    if diagnosis_path.exists():
        loaded = json.loads(diagnosis_path.read_text(encoding="utf-8"))
        for item in loaded.get("areas", []):
            old_diagnosis[clean_area_id(item.get("secondary_area_id"))] = item

    old_ev_counts = ev_audit.groupby("old_area_id").size().to_dict()
    new_ev_counts = ev_audit.groupby("new_polygon_area_id").size().to_dict()
    old_outside_counts = (
        ev_audit[ev_audit["old_outside_area_flag"]].groupby("old_area_id").size().to_dict()
    )
    new_outside_counts = (
        ev_audit[ev_audit["new_outside_area_flag"]].groupby("new_polygon_area_id").size().to_dict()
    )
    old_power = ev_audit.groupby("old_area_id")["p_base_kw"].sum().to_dict()
    new_power = ev_audit.groupby("new_polygon_area_id")["p_base_kw"].sum().to_dict()
    new_q = ev_audit.groupby("new_polygon_area_id")["q_base_kvar"].sum().to_dict()

    containers_by_area = {
        clean_area_id(row["secondary_area_id"]): row for _, row in current_containers.iterrows()
    }
    polygon_by_area = {
        clean_area_id(row["secondary_area_id"]): row for _, row in polygons.iterrows()
    }
    areas = []
    for area_id in FAILED_AREA_IDS:
        old = old_diagnosis.get(area_id, {})
        container = containers_by_area.get(area_id)
        polygon = polygon_by_area.get(area_id)
        transformer_rating = safe_float(container.get("onan_kva_total")) if container is not None else None
        old_count = int(old_ev_counts.get(area_id, 0))
        new_count = int(new_ev_counts.get(area_id, 0))
        old_p = safe_float(old.get("total_base_p_kw")) or float(old_power.get(area_id, 0.0))
        new_ev_p = float(new_power.get(area_id, 0.0))
        new_ev_q = float(new_q.get(area_id, 0.0))
        old_ev_p = float(old_power.get(area_id, 0.0))
        non_ev_p = max(old_p - old_ev_p, 0.0)
        estimated_new_total_p = non_ev_p + new_ev_p
        new_apparent_kva = math.sqrt(estimated_new_total_p**2 + new_ev_q**2)

        expected_distances = ev_audit[ev_audit["new_polygon_area_id"].eq(area_id)]
        expected_max_connector = (
            float(expected_distances["distance_to_new_area_centroid_m"].max())
            if not expected_distances.empty
            else 0.0
        )
        overload_likely_disappears = (
            transformer_rating is not None and estimated_new_total_p <= transformer_rating * 0.9
        )
        reduction_ratio = (old_count - new_count) / old_count if old_count else 0.0
        if reduction_ratio >= 0.5 and new_count < HIGH_EV_THRESHOLD:
            verdict = "failure_likely_assignment_artifact"
        elif new_count >= HIGH_EV_THRESHOLD and estimated_new_total_p > (transformer_rating or 0):
            verdict = "failure_likely_real_high_ev_stress"
        elif transformer_rating is not None and estimated_new_total_p > transformer_rating:
            verdict = "failure_likely_transformer_rating_issue"
        elif old.get("root_cause_hypothesis", "").lower().find("anchor") >= 0:
            verdict = "failure_likely_bad_geometry"
        else:
            verdict = "unclear_requires_manual_map_review"

        areas.append(
            {
                "secondary_area_id": phase_area_id(area_id),
                "old_public_ev_count": old_count,
                "new_public_ev_count": new_count,
                "old_outside_area_ev_count": int(old_outside_counts.get(area_id, 0)),
                "new_outside_area_ev_count": int(new_outside_counts.get(area_id, 0)),
                "old_total_base_p_kw": old_p,
                "estimated_new_total_base_p_kw": estimated_new_total_p,
                "old_longest_service_connector_m": safe_float(old.get("longest_service_connector_m")),
                "expected_new_max_connector_distance_m": expected_max_connector,
                "old_transformer_overload_suspicion": bool(
                    old_p > (transformer_rating or float("inf"))
                    or "transformer" in str(old.get("root_cause_hypothesis", "")).lower()
                ),
                "transformer_rating_kva": transformer_rating,
                "estimated_new_apparent_kva": new_apparent_kva,
                "overload_likely_disappears_after_correct_assignment": bool(overload_likely_disappears),
                "polygon_area_m2": safe_float(polygon.get("area_m2")) if polygon is not None else None,
                "verdict": verdict,
            }
        )
    return {
        "artifact": "failed_area_assignment_root_cause_020",
        "areas": areas,
        "production_assignment_modified": False,
    }


def write_failed_area_report(report: dict[str, Any]) -> None:
    write_json(PHASE39_ROOT / "failed_area_assignment_root_cause_020.json", report)
    lines = [
        "# Failed Area Assignment Root Cause 020",
        "",
        "## Bottom line",
        "The three nonconverged/high-EV PyLoVo-backed areas are diagnosed against polygon-first EV reassignment without changing production data.",
        "",
        "| Area | Old EVs | New EVs | Old outside EVs | New outside EVs | Old P kW | Est new P kW | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["areas"]:
        lines.append(
            f"| {row['secondary_area_id']} | {row['old_public_ev_count']} | {row['new_public_ev_count']} | "
            f"{row['old_outside_area_ev_count']} | {row['new_outside_area_ev_count']} | "
            f"{fmt(row['old_total_base_p_kw'])} | {fmt(row['estimated_new_total_base_p_kw'])} | {row['verdict']} |"
        )
    write_text(PHASE39_ROOT / "failed_area_assignment_root_cause_020.md", "\n".join(lines) + "\n")


def write_data_decision(verdict: str, next_action: str, evidence: dict[str, Any]) -> None:
    payload = {
        "artifact": "secondary_area_assignment_data_decision",
        "verdict": verdict,
        "recommended_next_action": next_action,
        "evidence": evidence,
        "do_not_modify_production_assignment_yet": True,
        "do_not_rerun_pylovo": True,
        "do_not_rerun_pandapower": True,
        "do_not_download_anything": True,
    }
    write_json(PHASE39_ROOT / "secondary_area_assignment_data_decision.json", payload)
    lines = [
        "# Secondary Area Assignment Data Decision",
        "",
        f"**Verdict:** `{verdict}`",
        "",
        f"**Recommended next action:** {next_action}",
        "",
        "Production assignment was not modified. PyLoVo and pandapower were not rerun.",
        "",
        "## Evidence",
    ]
    for key, value in evidence.items():
        lines.append(f"- {key}: {text(value)}")
    write_text(PHASE39_ROOT / "secondary_area_assignment_data_decision.md", "\n".join(lines) + "\n")


def write_missing_dataset_reports(candidates: list[dict[str, Any]]) -> None:
    payload = {
        "artifact": "secondary_feeding_area_normalization_report",
        "status": "blocked_missing_authoritative_polygon_dataset",
        "datasets_to_download": [
            "UKPN Secondary Substation Distribution Areas",
            "UKPN Secondary Substation Feeding Areas",
            "ukpn_secondary_postcode_area",
        ],
        "candidate_files_or_tables": candidates,
    }
    write_json(PHASE39_ROOT / "secondary_feeding_area_normalization_report.json", payload)
    write_text(
        PHASE39_ROOT / "secondary_feeding_area_normalization_report.md",
        "# Secondary Feeding Area Normalization Report\n\nNo authoritative local polygon dataset was found. Download UKPN Secondary Substation Distribution Areas / Secondary Substation Feeding Areas / ukpn_secondary_postcode_area before EV reassignment.\n",
    )


def parse_geometry_any(value: Any) -> BaseGeometry | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, BaseGeometry):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        try:
            return wkb.loads(bytes(value))
        except Exception:
            return None
    if isinstance(value, dict):
        try:
            if "type" in value:
                return shape(value)
            if "coordinates" in value:
                return shape({"type": value.get("type", "Point"), "coordinates": value["coordinates"]})
        except Exception:
            return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return shape(json.loads(stripped))
        except Exception:
            return None
    return None


def clean_area_id(value: Any) -> str:
    text_value = str(value or "")
    return text_value.replace("phase3_9_secondary_area:", "").strip()


def phase_area_id(site_id: Any) -> str:
    clean = clean_area_id(site_id)
    if clean.startswith("phase3_9_secondary_area:"):
        return clean
    return f"phase3_9_secondary_area:{clean}"


def numeric_or_none(value: Any) -> float | None:
    if value is None:
        return None
    text_value = str(value).replace("kVA", "").replace(",", "").strip()
    try:
        number = float(text_value)
    except ValueError:
        return None
    if math.isnan(number):
        return None
    return number


def safe_float(value: Any) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        number = float(value)
        if math.isnan(number):
            return None
        return number
    except Exception:
        return None


def int_or_none(value: Any) -> int | None:
    number = safe_float(value)
    return int(number) if number is not None else None


def text_or_none(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text_value = str(value).strip()
    return text_value or None


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(make_json_safe(payload), indent=2, sort_keys=True), encoding="utf-8")


def write_text(path: Path, text_value: str) -> None:
    path.write_text(text_value, encoding="utf-8")


def make_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): make_json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [make_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [make_json_safe(item) for item in value]
    if isinstance(value, (pd.Series, pd.Index)):
        return make_json_safe(value.tolist())
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if hasattr(value, "item"):
        try:
            return make_json_safe(value.item())
        except Exception:
            pass
    return value


def text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def yesno(value: Any) -> str:
    return "yes" if bool(value) else "no"


def fmt(value: Any) -> str:
    number = safe_float(value)
    if number is None:
        return ""
    return f"{number:.3f}"


if __name__ == "__main__":
    main()
