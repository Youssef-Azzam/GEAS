"""Generate Phase 3.9 RNM-lite topology candidate metadata.

Candidate profiles deliberately vary brownfield assumptions instead of trying
to find a single optimised future grid. Phase 4 stress testing can then compare
how these representative completions behave under future demand scenarios.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import yaml

from src.phase3_9.config import Phase39Config


AREA_ID_COLUMN = "secondary_area_id"
TOPOLOGY_CANDIDATES_PARQUET = "topology_candidates.parquet"


@dataclass(frozen=True)
class CandidateProfile:
    """Parameter profile for one representative Phase 3.9 topology candidate."""

    candidate_type: str
    candidate_rank: int
    feeder_count_multiplier: float
    cable_sizing_margin: float
    route_length_multiplier: float
    load_balance_tolerance: float
    spare_capacity_target: float
    brownfield_imperfection_factor: float
    description: str
    reinforcement_only: bool = False
    reinforcement_study: bool = False
    reinforcement_strategy: str = ""
    production_label_allowed: bool = True
    stress_label_allowed: bool = False
    baseline_existing_grid_candidate: bool = True
    review_only: bool = False
    feeder_count_min: int = 0
    feeder_count_max: int = 0
    transformer_parallel_multiplier: float = 1.0
    target_transformer_loading_percent: float = 80.0
    max_points_per_lateral_override: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Return a plain dict suitable for table metadata."""

        return self.__dict__.copy()


DEFAULT_CANDIDATE_PROFILES: tuple[CandidateProfile, ...] = (
    CandidateProfile(
        candidate_type="average_brownfield",
        candidate_rank=1,
        feeder_count_multiplier=1.00,
        cable_sizing_margin=1.25,
        route_length_multiplier=1.15,
        load_balance_tolerance=0.35,
        spare_capacity_target=0.15,
        brownfield_imperfection_factor=0.08,
        description="Representative brownfield-like LV completion using current baseline demand.",
    ),
    CandidateProfile(
        candidate_type="efficient_short_route",
        candidate_rank=2,
        feeder_count_multiplier=1.00,
        cable_sizing_margin=1.15,
        route_length_multiplier=0.95,
        load_balance_tolerance=0.25,
        spare_capacity_target=0.10,
        brownfield_imperfection_factor=0.03,
        description="Cleaner short-route candidate, still not claimed as observed cable truth.",
    ),
    CandidateProfile(
        candidate_type="weak_grid_conservative",
        candidate_rank=3,
        feeder_count_multiplier=1.25,
        cable_sizing_margin=1.45,
        route_length_multiplier=1.25,
        load_balance_tolerance=0.45,
        spare_capacity_target=0.25,
        brownfield_imperfection_factor=0.12,
        description="More conservative weak-grid candidate with extra feeders and sizing margin.",
    ),
    CandidateProfile(
        candidate_type="high_spare_capacity",
        candidate_rank=4,
        feeder_count_multiplier=1.15,
        cable_sizing_margin=1.75,
        route_length_multiplier=1.10,
        load_balance_tolerance=0.30,
        spare_capacity_target=0.40,
        brownfield_imperfection_factor=0.06,
        description="Candidate with higher spare capacity, not a future-EV-optimised design.",
    ),
    CandidateProfile(
        candidate_type="route_uncertainty_longer_paths",
        candidate_rank=5,
        feeder_count_multiplier=1.00,
        cable_sizing_margin=1.35,
        route_length_multiplier=1.60,
        load_balance_tolerance=0.50,
        spare_capacity_target=0.20,
        brownfield_imperfection_factor=0.18,
        description="Longer-path candidate representing route uncertainty and legacy constraints.",
    ),
)


def load_candidate_profiles(
    config: Phase39Config,
    *,
    include_reinforcement_profiles: bool = False,
    reinforcement_only: bool = False,
    candidate_types: list[str] | tuple[str, ...] | set[str] | None = None,
) -> list[CandidateProfile]:
    """Load candidate profiles from config, falling back to Phase 3.9 defaults."""

    selected_types = {str(value) for value in candidate_types or []}
    raw_profiles = _raw_profile_config(config)
    if not raw_profiles:
        profiles = [] if reinforcement_only else list(DEFAULT_CANDIDATE_PROFILES)
        if selected_types:
            profiles = [profile for profile in profiles if profile.candidate_type in selected_types]
        return profiles

    defaults = {profile.candidate_type: profile.as_dict() for profile in DEFAULT_CANDIDATE_PROFILES}
    profiles = []
    for index, item in enumerate(raw_profiles, start=1):
        candidate_type = str(item.get("candidate_type") or item.get("name") or "").strip()
        if not candidate_type:
            raise ValueError("Topology candidate profile missing candidate_type")
        merged = {**defaults.get(candidate_type, {}), **item}
        profile = CandidateProfile(
            candidate_type=candidate_type,
            candidate_rank=int(merged.get("candidate_rank", index)),
            feeder_count_multiplier=float(merged["feeder_count_multiplier"]),
            cable_sizing_margin=float(merged["cable_sizing_margin"]),
            route_length_multiplier=float(merged["route_length_multiplier"]),
            load_balance_tolerance=float(merged["load_balance_tolerance"]),
            spare_capacity_target=float(merged["spare_capacity_target"]),
            brownfield_imperfection_factor=float(merged["brownfield_imperfection_factor"]),
            description=str(merged.get("description", candidate_type)),
            reinforcement_only=bool(merged.get("reinforcement_only", False)),
            reinforcement_study=bool(merged.get("reinforcement_study", merged.get("reinforcement_only", False))),
            reinforcement_strategy=str(merged.get("reinforcement_strategy", "")),
            production_label_allowed=bool(merged.get("production_label_allowed", not bool(merged.get("reinforcement_only", False)))),
            stress_label_allowed=bool(merged.get("stress_label_allowed", bool(merged.get("reinforcement_only", False)))),
            baseline_existing_grid_candidate=bool(
                merged.get("baseline_existing_grid_candidate", not bool(merged.get("reinforcement_only", False)))
            ),
            review_only=bool(merged.get("review_only", False)),
            feeder_count_min=int(merged.get("feeder_count_min", 0) or 0),
            feeder_count_max=int(merged.get("feeder_count_max", 0) or 0),
            transformer_parallel_multiplier=float(merged.get("transformer_parallel_multiplier", 1.0) or 1.0),
            target_transformer_loading_percent=float(merged.get("target_transformer_loading_percent", 80.0) or 80.0),
            max_points_per_lateral_override=int(merged.get("max_points_per_lateral_override", 0) or 0),
        )
        if reinforcement_only and not profile.reinforcement_only:
            continue
        if profile.reinforcement_only and not include_reinforcement_profiles:
            continue
        if selected_types and profile.candidate_type not in selected_types:
            continue
        profiles.append(profile)
    return sorted(profiles, key=lambda profile: profile.candidate_rank)


def build_topology_candidate_table(
    config: Phase39Config,
    secondary_area_containers: gpd.GeoDataFrame | pd.DataFrame | str | Path,
    feeder_clusters: pd.DataFrame | str | Path,
    *,
    selected_area_ids: list[str] | None = None,
    include_reinforcement_profiles: bool = False,
    reinforcement_only: bool = False,
    candidate_types: list[str] | tuple[str, ...] | set[str] | None = None,
) -> pd.DataFrame:
    """Build topology-candidate metadata rows for selected secondary areas."""

    containers = _load_containers(secondary_area_containers)
    clusters = _load_feeder_clusters(feeder_clusters)
    area_ids = selected_area_ids or sorted(clusters[AREA_ID_COLUMN].dropna().astype(str).unique().tolist())
    profiles = load_candidate_profiles(
        config,
        include_reinforcement_profiles=include_reinforcement_profiles,
        reinforcement_only=reinforcement_only,
        candidate_types=candidate_types,
    )
    rows = []

    for area_id in area_ids:
        area_clusters = clusters[clusters[AREA_ID_COLUMN].astype(str).eq(str(area_id))]
        if area_clusters.empty:
            continue
        area = containers[containers[AREA_ID_COLUMN].astype(str).eq(str(area_id))]
        base_feeder_count = int(area_clusters["feeder_cluster_id"].nunique())
        demand_point_count = int(area_clusters["demand_point_id"].nunique())
        estimated_p_kw = float(area_clusters["estimated_p_kw"].sum())
        estimated_q_kvar = float(area_clusters["estimated_q_kvar"].sum())
        customer_proxy = float(area_clusters.get("customer_proxy", pd.Series(dtype=float)).sum())
        public_ev_count = int(area_clusters["demand_type"].eq("public_ev").sum())
        onan_kva_total = _first_numeric(area, "onan_kva_total")
        central_london_like = _first_bool(area, "central_london_like")
        meshed_lv_required_review = _first_bool(area, "meshed_lv_required_review")
        radial_assumption_validity = _first_string(
            area,
            "radial_assumption_validity",
            "representative_radial_screening_only",
        )
        urban_density_class = _first_string(area, "urban_density_class", "unknown")
        dense_caveat = (
            "representative_radial_approximation_for_dense_area"
            if central_london_like
            else ""
        )

        for profile in profiles:
            candidate_feeder_count = max(1, int(round(base_feeder_count * profile.feeder_count_multiplier)))
            if profile.feeder_count_min > 0:
                candidate_feeder_count = max(candidate_feeder_count, profile.feeder_count_min)
            if profile.feeder_count_max > 0:
                candidate_feeder_count = min(candidate_feeder_count, profile.feeder_count_max)
            topology_candidate_id = f"phase3_9_topology:{area_id}:{profile.candidate_type}"
            review_reason = "missing_transformer_onan_kva" if onan_kva_total is None else ""
            if dense_caveat:
                review_reason = ";".join(reason for reason in [review_reason, dense_caveat] if reason)
            if profile.reinforcement_study:
                review_reason = ";".join(
                    reason
                    for reason in [
                        review_reason,
                        "reinforcement_planning_candidate_not_existing_grid_truth",
                        profile.reinforcement_strategy,
                    ]
                    if reason
                )
            rows.append(
                {
                    "topology_candidate_id": topology_candidate_id,
                    AREA_ID_COLUMN: str(area_id),
                    "candidate_type": profile.candidate_type,
                    "candidate_rank": profile.candidate_rank,
                    "constructor_name": "phase3_9_lv_feeder_generator",
                    "base_feeder_count": base_feeder_count,
                    "candidate_feeder_count": candidate_feeder_count,
                    "demand_point_count": demand_point_count,
                    "estimated_p_kw": estimated_p_kw,
                    "estimated_q_kvar": estimated_q_kvar,
                    "customer_proxy": customer_proxy,
                    "public_ev_count": public_ev_count,
                    "onan_kva_total": onan_kva_total,
                    "feeder_count_multiplier": profile.feeder_count_multiplier,
                    "cable_sizing_margin": profile.cable_sizing_margin,
                    "route_length_multiplier": profile.route_length_multiplier,
                    "load_balance_tolerance": profile.load_balance_tolerance,
                    "spare_capacity_target": profile.spare_capacity_target,
                    "brownfield_imperfection_factor": profile.brownfield_imperfection_factor,
                    "reinforcement_only": profile.reinforcement_only,
                    "reinforcement_study": profile.reinforcement_study,
                    "reinforcement_strategy": profile.reinforcement_strategy,
                    "production_label_allowed": profile.production_label_allowed,
                    "stress_label_allowed": profile.stress_label_allowed,
                    "baseline_existing_grid_candidate": profile.baseline_existing_grid_candidate,
                    "review_only": bool(profile.review_only or (profile.reinforcement_study and central_london_like)),
                    "feeder_count_min": profile.feeder_count_min,
                    "feeder_count_max": profile.feeder_count_max,
                    "transformer_parallel_multiplier": profile.transformer_parallel_multiplier,
                    "target_transformer_loading_percent": profile.target_transformer_loading_percent,
                    "max_points_per_lateral_override": profile.max_points_per_lateral_override,
                    "urban_density_class": urban_density_class,
                    "central_london_like": central_london_like,
                    "meshed_lv_required_review": meshed_lv_required_review,
                    "radial_assumption_validity": radial_assumption_validity,
                    "central_dense_caveat": bool(central_london_like),
                    "dense_area_caveat": dense_caveat,
                    "description": profile.description,
                    "source_class": "phase3_9_reinforcement_candidate_profile"
                    if profile.reinforcement_study
                    else "phase3_9_candidate_profile",
                    "route_truth_status": "candidate_route_prior_not_observed_cable_truth",
                    "electrical_truth_status": "synthetic_reinforcement_candidate_not_existing_grid_truth"
                    if profile.reinforcement_study
                    else "synthetic_voltage_safe_candidate_not_observed_network",
                    "review_required": bool(
                        onan_kva_total is None
                        or meshed_lv_required_review
                        or profile.reinforcement_study
                        or profile.review_only
                    ),
                    "review_reason": review_reason,
                }
            )

    return pd.DataFrame(rows, columns=_candidate_columns())


def write_topology_candidate_table(
    config: Phase39Config,
    secondary_area_containers: gpd.GeoDataFrame | pd.DataFrame | str | Path,
    feeder_clusters: pd.DataFrame | str | Path,
    *,
    snapshot_dir: str | Path | None = None,
    selected_area_ids: list[str] | None = None,
    include_reinforcement_profiles: bool = False,
    reinforcement_only: bool = False,
    candidate_types: list[str] | tuple[str, ...] | set[str] | None = None,
) -> pd.DataFrame:
    """Build and persist `topology_candidates.parquet` into a snapshot."""

    target_dir = _resolve_snapshot_dir(config, snapshot_dir)
    candidates = build_topology_candidate_table(
        config,
        secondary_area_containers,
        feeder_clusters,
        selected_area_ids=selected_area_ids,
        include_reinforcement_profiles=include_reinforcement_profiles,
        reinforcement_only=reinforcement_only,
        candidate_types=candidate_types,
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    candidates.to_parquet(target_dir / TOPOLOGY_CANDIDATES_PARQUET)
    return candidates


def _raw_profile_config(config: Phase39Config) -> list[dict[str, Any]]:
    if not config.config_path.exists():
        return []
    loaded = yaml.safe_load(config.config_path.read_text(encoding="utf-8")) or {}
    raw = loaded.get("topology_candidates", {}) or {}
    profiles = raw.get("profiles", []) if isinstance(raw, dict) else []
    return [dict(item) for item in profiles]


def _load_containers(value: gpd.GeoDataFrame | pd.DataFrame | str | Path) -> gpd.GeoDataFrame:
    if isinstance(value, (str, Path)):
        gdf = gpd.read_parquet(value)
    elif isinstance(value, gpd.GeoDataFrame):
        gdf = value.copy()
    else:
        gdf = gpd.GeoDataFrame(value.copy(), geometry="area_geometry", crs="EPSG:27700")
    if "area_geometry" in gdf.columns:
        gdf = gdf.set_geometry("area_geometry")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:27700")
    return gdf.to_crs("EPSG:27700")


def _load_feeder_clusters(value: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(value, (str, Path)):
        return pd.read_parquet(value)
    return value.copy()


def _resolve_snapshot_dir(config: Phase39Config, snapshot_dir: str | Path | None) -> Path:
    if snapshot_dir:
        return Path(snapshot_dir)
    if config.latest_snapshot_path.exists():
        latest = json.loads(config.latest_snapshot_path.read_text(encoding="utf-8"))
        root = Path(latest.get("topology_root", ""))
        if root.exists():
            return root
    snapshots = sorted(path for path in config.snapshot_root.glob("snapshot=*") if path.is_dir())
    if snapshots:
        return snapshots[-1]
    raise FileNotFoundError("No Phase 3.9 snapshot found. Run the Phase 3.9 skeleton CLI first.")


def _first_numeric(frame: pd.DataFrame, column: str) -> float | None:
    if frame.empty or column not in frame.columns:
        return None
    parsed = pd.to_numeric(frame[column], errors="coerce").dropna()
    return float(parsed.iloc[0]) if not parsed.empty else None


def _first_bool(frame: pd.DataFrame, column: str) -> bool:
    if frame.empty or column not in frame.columns:
        return False
    value = frame[column].dropna()
    if value.empty:
        return False
    return bool(value.iloc[0])


def _first_string(frame: pd.DataFrame, column: str, default: str) -> str:
    if frame.empty or column not in frame.columns:
        return default
    value = frame[column].dropna().astype(str)
    if value.empty:
        return default
    return str(value.iloc[0])


def _candidate_columns() -> list[str]:
    return [
        "topology_candidate_id",
        AREA_ID_COLUMN,
        "candidate_type",
        "candidate_rank",
        "constructor_name",
        "base_feeder_count",
        "candidate_feeder_count",
        "demand_point_count",
        "estimated_p_kw",
        "estimated_q_kvar",
        "customer_proxy",
        "public_ev_count",
        "onan_kva_total",
        "feeder_count_multiplier",
        "cable_sizing_margin",
        "route_length_multiplier",
        "load_balance_tolerance",
        "spare_capacity_target",
        "brownfield_imperfection_factor",
        "reinforcement_only",
        "reinforcement_study",
        "reinforcement_strategy",
        "production_label_allowed",
        "stress_label_allowed",
        "baseline_existing_grid_candidate",
        "review_only",
        "feeder_count_min",
        "feeder_count_max",
        "transformer_parallel_multiplier",
        "target_transformer_loading_percent",
        "max_points_per_lateral_override",
        "urban_density_class",
        "central_london_like",
        "meshed_lv_required_review",
        "radial_assumption_validity",
        "central_dense_caveat",
        "dense_area_caveat",
        "description",
        "source_class",
        "route_truth_status",
        "electrical_truth_status",
        "review_required",
        "review_reason",
    ]
