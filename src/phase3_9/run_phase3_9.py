"""Complete runner for the Phase 3.9 London RNM-lite pilot."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import geopandas as gpd
import pandas as pd
import yaml

from src.phase3_9.config import Phase39Config, load_phase39_config
from src.phase3_9.demand_point_builder import build_lv_demand_points
from src.phase3_9.feeder_clustering import build_feeder_clusters
from src.phase3_9.lv_feeder_generator import build_lv_feeder_topologies
from src.phase3_9.pandapower_builder import build_pandapower_networks
from src.phase3_9.paths import create_snapshot_layout, write_json, write_latest_snapshot
from src.phase3_9.preflight import run_preflight
from src.phase3_9.provenance import build_snapshot_metadata
from src.phase3_9.road_graph_builder import export_road_graph_layers
from src.phase3_9.secondary_area_builder import build_secondary_area_containers


TRUTH_STATEMENT = "This is a representative RNM-lite LV completion, not exact hidden UKPN cable truth."
AREA_ID_COLUMN = "secondary_area_id"
DEFAULT_PILOT_LIMIT = 20
PILOT_MODES = {
    "balanced",
    "high_public_ev",
    "high_public_ev_repair",
    "public_ev_moderate",
    "no_public_ev",
    "broken_phase3_8_regions",
    "explicit_secondary_area_ids",
    "full_london",
}


@dataclass(frozen=True)
class Phase39RunOptions:
    """Runtime options for the Phase 3.9 London pilot runner."""

    pilot_mode: str = "balanced"
    pilot_limit: int = DEFAULT_PILOT_LIMIT
    secondary_area_ids: tuple[str, ...] = ()
    full_london: bool = False
    confirm_full_run: bool = False
    snapshot_id: str | None = None
    metadata_only: bool = False
    command_line_args: tuple[str, ...] = ()


def run_phase3_9_london_rnm_lite(
    config: Phase39Config | None = None,
    *,
    config_path: str | Path | None = None,
    snapshot_id: str | None = None,
    pilot_mode: str = "balanced",
    pilot_limit: int = DEFAULT_PILOT_LIMIT,
    secondary_area_ids: list[str] | tuple[str, ...] | None = None,
    full_london: bool = False,
    confirm_full_run: bool = False,
    metadata_only: bool = False,
    command_line_args: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run the Phase 3.9 London RNM-lite pipeline end to end."""

    resolved_config = config or load_phase39_config(config_path)
    options = Phase39RunOptions(
        pilot_mode=_resolve_mode(pilot_mode, secondary_area_ids, full_london),
        pilot_limit=int(pilot_limit),
        secondary_area_ids=tuple(secondary_area_ids or ()),
        full_london=bool(full_london),
        confirm_full_run=bool(confirm_full_run),
        snapshot_id=snapshot_id,
        metadata_only=metadata_only,
        command_line_args=tuple(command_line_args or ()),
    )
    if options.full_london and not options.confirm_full_run:
        return {
            "status": "full_london_confirmation_required",
            "message": "--full-london requires --confirm-full-run.",
        }

    preflight = run_preflight(resolved_config)
    if not preflight.passed:
        return {
            "status": "preflight_failed",
            "preflight": preflight.to_dict(),
            "snapshot": None,
        }

    paths = create_snapshot_layout(
        resolved_config.snapshot_root,
        resolved_config.latest_snapshot_path,
        snapshot_id=options.snapshot_id,
    )

    if options.metadata_only:
        metadata = build_snapshot_metadata(resolved_config, paths, preflight)
        metadata.update(
            {
                "phase3_9_snapshot_id": paths.snapshot_id,
                "truth_statement": TRUTH_STATEMENT,
                "algorithm_status": "metadata_only",
                "command_line_args": list(options.command_line_args),
            }
        )
        write_json(paths.metadata_path, metadata)
        write_latest_snapshot(paths, metadata)
        return _base_result("snapshot_created", paths, preflight, metadata)

    stage_status: list[dict[str, Any]] = []
    stage_status.append({"stage": "preflight", "status": preflight.gate})

    containers = build_secondary_area_containers(
        resolved_config,
        resolved_config.implementation_root,
        snapshot_dir=paths.snapshot_dir,
    )
    stage_status.append({"stage": "secondary_area_containers", "rows": int(len(containers))})

    selected_area_ids = select_pilot_secondary_area_ids(containers, options, resolved_config)
    if not selected_area_ids:
        raise RuntimeError("Pilot selection returned no secondary areas.")
    (paths.snapshot_dir / "pilot_area_selection.json").write_text(
        json.dumps(
            {
                "pilot_mode": options.pilot_mode,
                "pilot_limit": options.pilot_limit,
                "full_london": options.full_london,
                "selected_area_count": len(selected_area_ids),
                "selected_secondary_area_ids": selected_area_ids,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    stage_status.append({"stage": "pilot_selection", "rows": len(selected_area_ids), "mode": options.pilot_mode})

    demand_points = build_lv_demand_points(
        resolved_config,
        containers,
        inputs={"snapshot_dir": paths.snapshot_dir},
    )
    stage_status.append({"stage": "lv_demand_points", "rows": int(len(demand_points))})

    road_report = export_road_graph_layers(
        resolved_config,
        containers,
        demand_points,
        snapshot_dir=paths.snapshot_dir,
        max_areas=len(selected_area_ids),
        selected_area_ids=selected_area_ids,
    )
    stage_status.append({"stage": "road_graph", "rows": int(road_report.get("road_edge_count", 0))})

    feeder_clusters = build_feeder_clusters(
        resolved_config,
        containers,
        demand_points,
        snapshot_dir=paths.snapshot_dir,
        selected_area_ids=selected_area_ids,
        max_areas=len(selected_area_ids),
    )
    stage_status.append({"stage": "feeder_clustering", "rows": int(len(feeder_clusters))})

    reinforcement_mode = options.pilot_mode == "high_public_ev_repair"
    candidates, nodes, edges = build_lv_feeder_topologies(
        resolved_config,
        containers,
        demand_points,
        feeder_clusters,
        snapshot_dir=paths.snapshot_dir,
        selected_area_ids=selected_area_ids,
        include_reinforcement_profiles=reinforcement_mode,
        reinforcement_only=reinforcement_mode,
    )
    stage_status.append(
        {
            "stage": "topology_generation",
            "candidates": int(len(candidates)),
            "nodes": int(len(nodes)),
            "edges": int(len(edges)),
        }
    )

    qa_results = build_pandapower_networks(
        resolved_config,
        nodes,
        edges,
        demand_points,
        candidates,
        snapshot_dir=paths.snapshot_dir,
    )
    pass_count = int(qa_results["qa_pass"].sum()) if not qa_results.empty else 0
    fail_count = int((~qa_results["qa_pass"]).sum()) if not qa_results.empty else 0
    stage_status.append({"stage": "pandapower_qa", "qa_pass": pass_count, "qa_fail": fail_count})

    candidate_summary = _build_candidate_summary(candidates, qa_results)
    candidate_summary.to_parquet(paths.snapshot_dir / "candidate_summary.parquet")

    metadata = build_phase39_metadata(
        resolved_config,
        paths,
        preflight,
        options,
        selected_area_ids,
        candidates,
        qa_results,
        stage_status,
    )
    write_json(paths.metadata_path, metadata)

    latest_updated = False
    if pass_count > 0:
        write_latest_snapshot(paths, metadata)
        latest_updated = True

    return {
        "status": "completed" if pass_count > 0 else "completed_no_qa_pass",
        "phase3_9_snapshot_id": paths.snapshot_id,
        "snapshot": {
            "snapshot_dir": str(paths.snapshot_dir),
            "metadata_path": str(paths.metadata_path),
            "latest_snapshot_path": str(paths.latest_snapshot_path),
            "latest_updated": latest_updated,
        },
        "pilot": {
            "mode": options.pilot_mode,
            "selected_area_count": len(selected_area_ids),
            "selected_secondary_area_ids": selected_area_ids,
        },
        "qa": {
            "candidate_count": int(len(qa_results)),
            "qa_pass_count": pass_count,
            "qa_fail_count": fail_count,
            "phase4_consumable_count": int(qa_results.get("phase4_consumable", pd.Series(dtype=bool)).sum())
            if not qa_results.empty
            else 0,
        },
        "preflight": preflight.to_dict(),
        "metadata": metadata,
    }


def select_pilot_secondary_area_ids(
    containers: gpd.GeoDataFrame | pd.DataFrame,
    options: Phase39RunOptions,
    config: Phase39Config | None = None,
) -> list[str]:
    """Select Phase 3.9 pilot secondary-area ids from container metadata."""

    frame = pd.DataFrame(containers.copy())
    if frame.empty:
        return []
    frame[AREA_ID_COLUMN] = frame[AREA_ID_COLUMN].astype(str)
    if options.full_london or options.pilot_mode == "full_london":
        return frame.sort_values(AREA_ID_COLUMN)[AREA_ID_COLUMN].tolist()
    if options.secondary_area_ids or options.pilot_mode == "explicit_secondary_area_ids":
        requested = [str(value) for value in options.secondary_area_ids]
        available = set(frame[AREA_ID_COLUMN])
        return [value for value in requested if value in available]

    limit = max(1, int(options.pilot_limit or DEFAULT_PILOT_LIMIT))
    enriched = frame.copy()
    for column in ("public_ev_count", "customer_count", "uprn_count", "road_edge_count", "data_quality_score"):
        if column not in enriched.columns:
            enriched[column] = 0
        enriched[column] = pd.to_numeric(enriched[column], errors="coerce").fillna(0)

    if options.pilot_mode == "high_public_ev":
        selected = enriched.sort_values(
            ["public_ev_count", "customer_count", AREA_ID_COLUMN],
            ascending=[False, False, True],
        ).head(limit)
    elif options.pilot_mode == "high_public_ev_repair":
        selected = _high_public_ev_repair_selection(enriched, limit)
    elif options.pilot_mode == "public_ev_moderate":
        selected = _public_ev_moderate_selection(enriched, limit, config)
    elif options.pilot_mode == "no_public_ev":
        selected = enriched[enriched["public_ev_count"].eq(0)].sort_values(
            ["customer_count", "uprn_count", AREA_ID_COLUMN],
            ascending=[False, False, True],
        ).head(limit)
    elif options.pilot_mode == "broken_phase3_8_regions":
        if "review_required" not in enriched.columns:
            enriched["review_required"] = False
        selected = enriched.sort_values(
            ["review_required", "public_ev_count", "road_edge_count", AREA_ID_COLUMN],
            ascending=[False, False, False, True],
        ).head(limit)
    else:
        selected = _balanced_selection(enriched, limit)
    return selected[AREA_ID_COLUMN].astype(str).tolist()


def build_phase39_metadata(
    config: Phase39Config,
    paths: Any,
    preflight: Any,
    options: Phase39RunOptions,
    selected_area_ids: list[str],
    candidates: pd.DataFrame,
    qa_results: pd.DataFrame,
    stage_status: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build final full-run metadata for a Phase 3.9 snapshot."""

    base = build_snapshot_metadata(config, paths, preflight)
    qa_pass_count = int(qa_results["qa_pass"].sum()) if not qa_results.empty else 0
    qa_fail_count = int((~qa_results["qa_pass"]).sum()) if not qa_results.empty else 0
    base.update(
        {
            "phase3_9_snapshot_id": paths.snapshot_id,
            "phase39_snapshot_id": paths.snapshot_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "truth_statement": TRUTH_STATEMENT,
            "building_caveat": (
                "Buildings, UPRNs, roads, and water are geospatial priors for RNM-lite completion; "
                "they are not exact hidden UKPN service or cable truth."
            ),
            "topology_method": "UKPN-anchored London RNM-lite LV/MV completion with OS civil-routing priors",
            "candidate_types": sorted(candidates["candidate_type"].dropna().astype(str).unique().tolist())
            if not candidates.empty
            else [],
            "config_hash": _sha256_file(config.config_path),
            "git_commit": _git_commit(config.project_root),
            "command_line_args": list(options.command_line_args),
            "pilot_selection": {
                "pilot_mode": options.pilot_mode,
                "pilot_limit": options.pilot_limit,
                "full_london": options.full_london,
                "selected_area_count": len(selected_area_ids),
                "selected_secondary_area_ids": selected_area_ids,
            },
            "pass_fail_counts": {
                "candidate_count": int(len(qa_results)),
                "qa_pass_count": qa_pass_count,
                "qa_fail_count": qa_fail_count,
                "phase4_consumable_count": int(qa_results.get("phase4_consumable", pd.Series(dtype=bool)).sum())
                if not qa_results.empty
                else 0,
            },
            "latest_snapshot_update_policy": (
                "latest_snapshot.json is updated only when at least one topology candidate has qa_pass=True."
            ),
            "latest_snapshot_updated": qa_pass_count > 0,
            "pipeline_stages": stage_status,
            "input_os_file_paths": {
                key: str(item.path)
                for key, item in {**config.required_inputs, **config.optional_inputs}.items()
                if key.startswith("os_") or "openmap" in key or "london_boundary" in key
            },
            "input_ukpn_snapshot_ids": {
                key: _snapshot_id_from_path(item.path)
                for key, item in config.required_inputs.items()
                if "ukpn" in key or key.startswith("phase")
            },
            "algorithm_status": "full_phase3_9_pipeline_completed",
        }
    )
    return base


def _balanced_selection(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    high_count = max(1, limit // 3)
    no_ev_count = max(1, limit // 3)
    remaining_count = max(0, limit - high_count - no_ev_count)
    high = frame.sort_values(["public_ev_count", "customer_count", AREA_ID_COLUMN], ascending=[False, False, True]).head(high_count)
    no_ev = frame[frame["public_ev_count"].eq(0)].sort_values(
        ["customer_count", "uprn_count", AREA_ID_COLUMN],
        ascending=[False, False, True],
    ).head(no_ev_count)
    used = set(pd.concat([high, no_ev], ignore_index=True)[AREA_ID_COLUMN].astype(str))
    remaining = frame[~frame[AREA_ID_COLUMN].astype(str).isin(used)].sort_values(
        ["customer_count", "public_ev_count", "road_edge_count", AREA_ID_COLUMN],
        ascending=[False, False, False, True],
    ).head(remaining_count)
    return pd.concat([high, no_ev, remaining], ignore_index=True).drop_duplicates(AREA_ID_COLUMN).head(limit)


def _high_public_ev_repair_selection(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Select a bounded set of EV-heavy areas for reinforcement stress study only."""

    working = frame.copy()
    for column in ("central_london_like", "meshed_lv_required_review", "review_required"):
        if column not in working.columns:
            working[column] = False
        working[column] = working[column].fillna(False).astype(bool)
    if "onan_kva_total" not in working.columns:
        working["onan_kva_total"] = 0.0
    working["onan_kva_total"] = pd.to_numeric(working["onan_kva_total"], errors="coerce").fillna(0.0)
    ev_pool = working[working["public_ev_count"].gt(0)].copy()
    if ev_pool.empty:
        ev_pool = working.copy()
    ev_pool["_has_rating_rank"] = ~ev_pool["onan_kva_total"].gt(0)
    ev_pool["_central_dense_rank"] = ~(ev_pool["central_london_like"] | ev_pool["meshed_lv_required_review"])
    return ev_pool.sort_values(
        [
            "public_ev_count",
            "_has_rating_rank",
            "_central_dense_rank",
            "customer_count",
            AREA_ID_COLUMN,
        ],
        ascending=[False, True, True, False, True],
    ).head(limit)


def _public_ev_moderate_selection(
    frame: pd.DataFrame,
    limit: int,
    config: Phase39Config | None = None,
) -> pd.DataFrame:
    """Select public-EV-bearing areas that are plausible for a first QA pilot."""

    settings = _public_ev_moderate_settings(config)
    min_public_ev_count = int(settings.get("min_public_ev_count", 1))
    max_public_ev_count = int(settings.get("max_public_ev_count", 5))
    max_uprn_count = float(settings.get("max_uprn_count", 2500))
    max_building_count = float(settings.get("max_building_count", 750))
    prefer_non_central_dense = bool(settings.get("prefer_non_central_dense", True))
    prefer_observed_transformer_rating = bool(settings.get("prefer_observed_transformer_rating", True))
    exclude_missing_transformer_rating_when_possible = bool(
        settings.get("exclude_missing_transformer_rating_when_possible", True)
    )
    exclude_review_required_when_possible = bool(settings.get("exclude_review_required_when_possible", True))

    working = frame.copy()
    for column in ("building_count", "onan_kva_total"):
        if column not in working.columns:
            working[column] = 0
        working[column] = pd.to_numeric(working[column], errors="coerce").fillna(0)
    for column in (
        "central_london_like",
        "meshed_lv_required_review",
        "review_required",
        "redacted_site_risk",
        "redacted_or_missing_source",
    ):
        if column not in working.columns:
            working[column] = False
        working[column] = working[column].fillna(False).astype(bool)
    if "transformer_rating_source" not in working.columns:
        working["transformer_rating_source"] = ""

    public_ev_pool = working[working["public_ev_count"].ge(min_public_ev_count)].copy()
    moderate_pool = public_ev_pool[public_ev_pool["public_ev_count"].le(max_public_ev_count)].copy()
    if moderate_pool.empty:
        moderate_pool = public_ev_pool.copy()

    manageable = moderate_pool[
        moderate_pool["uprn_count"].le(max_uprn_count) & moderate_pool["building_count"].le(max_building_count)
    ].copy()
    if manageable.empty:
        manageable = moderate_pool.copy()

    selectable = manageable
    if exclude_missing_transformer_rating_when_possible:
        with_rating = selectable[_has_observed_or_high_confidence_rating(selectable)]
        if not with_rating.empty:
            selectable = with_rating
    if exclude_review_required_when_possible:
        no_review = selectable[~selectable["review_required"]]
        if not no_review.empty:
            selectable = no_review

    ranked = _rank_public_ev_moderate_candidates(
        selectable,
        prefer_non_central_dense=prefer_non_central_dense,
        prefer_observed_transformer_rating=prefer_observed_transformer_rating,
    )
    if len(ranked) >= limit:
        return ranked.head(limit)

    used = set(ranked[AREA_ID_COLUMN].astype(str))
    fallback = _rank_public_ev_moderate_candidates(
        public_ev_pool[~public_ev_pool[AREA_ID_COLUMN].astype(str).isin(used)].copy(),
        prefer_non_central_dense=prefer_non_central_dense,
        prefer_observed_transformer_rating=prefer_observed_transformer_rating,
    )
    return pd.concat([ranked, fallback], ignore_index=True).drop_duplicates(AREA_ID_COLUMN).head(limit)


def _public_ev_moderate_settings(config: Phase39Config | None = None) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "min_public_ev_count": 1,
        "max_public_ev_count": 5,
        "max_uprn_count": 2500,
        "max_building_count": 750,
        "prefer_non_central_dense": True,
        "prefer_observed_transformer_rating": True,
        "exclude_missing_transformer_rating_when_possible": True,
        "exclude_review_required_when_possible": True,
    }
    if config is None or not config.config_path.exists():
        return defaults
    try:
        raw = yaml.safe_load(config.config_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return defaults
    configured = (
        raw.get("pilot_selection", {})
        .get("public_ev_moderate", {})
    )
    if isinstance(configured, dict):
        defaults.update(configured)
    return defaults


def _has_observed_or_high_confidence_rating(frame: pd.DataFrame) -> pd.Series:
    source = frame["transformer_rating_source"].fillna("").astype(str).str.lower()
    missing_like = source.str.contains("missing|unknown|null|none|redacted", regex=True)
    inferred_like = source.str.contains("inferred", regex=False)
    return frame["onan_kva_total"].gt(0) & ~missing_like & ~inferred_like


def _rank_public_ev_moderate_candidates(
    frame: pd.DataFrame,
    *,
    prefer_non_central_dense: bool,
    prefer_observed_transformer_rating: bool,
) -> pd.DataFrame:
    if frame.empty:
        return frame
    ranked = frame.copy()
    ranked["_central_dense_rank"] = (
        ranked["central_london_like"] | ranked["meshed_lv_required_review"]
        if prefer_non_central_dense
        else False
    )
    ranked["_review_rank"] = ranked["review_required"]
    ranked["_redaction_rank"] = ranked["redacted_site_risk"] | ranked["redacted_or_missing_source"]
    ranked["_rating_rank"] = (
        ~_has_observed_or_high_confidence_rating(ranked) if prefer_observed_transformer_rating else False
    )
    return ranked.sort_values(
        [
            "_central_dense_rank",
            "_review_rank",
            "_redaction_rank",
            "_rating_rank",
            "public_ev_count",
            "uprn_count",
            "building_count",
            "customer_count",
            AREA_ID_COLUMN,
        ],
        ascending=[True, True, True, True, True, True, True, True, True],
    )


def _build_candidate_summary(candidates: pd.DataFrame, qa_results: pd.DataFrame) -> pd.DataFrame:
    if candidates.empty:
        return pd.DataFrame()
    summary = candidates.merge(qa_results, on=["topology_candidate_id", AREA_ID_COLUMN], how="left")
    keep = [
        "topology_candidate_id",
        AREA_ID_COLUMN,
        "candidate_type",
        "candidate_rank",
        "candidate_feeder_count",
        "demand_point_count",
        "estimated_p_kw",
        "converged",
        "qa_pass",
        "phase4_consumable",
        "failure_reason",
    ]
    return summary[[column for column in keep if column in summary.columns]]


def _base_result(status: str, paths: Any, preflight: Any, metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": status,
        "phase3_9_snapshot_id": paths.snapshot_id,
        "snapshot": {
            "snapshot_dir": str(paths.snapshot_dir),
            "metadata_path": str(paths.metadata_path),
            "latest_snapshot_path": str(paths.latest_snapshot_path),
            "pandapower_nets_dir": str(paths.pandapower_nets_dir),
            "latest_updated": True,
        },
        "preflight": preflight.to_dict(),
        "metadata": metadata,
    }


def _resolve_mode(
    pilot_mode: str,
    secondary_area_ids: list[str] | tuple[str, ...] | None,
    full_london: bool,
) -> str:
    if full_london:
        return "full_london"
    if secondary_area_ids:
        return "explicit_secondary_area_ids"
    if pilot_mode not in PILOT_MODES:
        raise ValueError(f"Unknown Phase 3.9 pilot mode: {pilot_mode}")
    return pilot_mode


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            text=True,
            capture_output=True,
            check=True,
        )
    except Exception:
        return None
    return result.stdout.strip() or None


def _snapshot_id_from_path(path: Path) -> str | None:
    for part in reversed(path.parts):
        if part.startswith("snapshot="):
            return part.removeprefix("snapshot=")
    return None
