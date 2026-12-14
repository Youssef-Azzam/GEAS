"""Consolidate Phase 3.9 rehearsal partitions and select canonical candidates."""

from __future__ import annotations

from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd


AREA_ID_COLUMN = "secondary_area_id"
DEFAULT_SNAPSHOT_ID = "phase39_rehearsal_1000_topology_001"
TOPOLOGY_ROOT = Path("implementation_root") / "topology" / "phase3_9"

PRODUCTION_STATUS = {"production_ready", "production_ready_with_caveats"}
FALLBACK_STATUS = {"fallback_representative_ready"}
NON_PRODUCTION_STATUS = {"reinforcement_only", "stress_only", "review_required", "generation_failed"}
PRODUCTION_CANDIDATE_TYPES = [
    "average_brownfield",
    "efficient_short_route",
    "high_spare_capacity",
    "route_uncertainty_longer_paths",
    "weak_grid_conservative",
]
FALLBACK_CANDIDATE_TYPES = [
    "split_feeder_repair",
    "stronger_cable_repair",
    "split_secondary_area_repair",
    "dedicated_ev_transformer_repair",
    "central_dense_review_only",
    "reinforcement_stress_only",
]
TRANSFORMER_SOURCE_RANK = {
    "ukpn_secondary_transformers": 0,
    "ukpn_secondary_site_transformers": 0,
    "ukpn_secondary_postcode_area": 1,
    "ukpn_utilisation_band": 2,
    "inferred_parallel_equivalent": 3,
    "catalogue_inferred": 4,
    "fallback_catalogue": 5,
    "redacted": 6,
    "missing": 7,
    "unknown": 8,
    "": 9,
}


def concat_nonempty_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    usable_frames = []
    empty_schema = None
    columns: list[Any] = []
    for frame in frames:
        if len(frame.columns) > 0:
            columns.extend(column for column in frame.columns if column not in columns)
        if frame.empty or frame.dropna(how="all").empty:
            if empty_schema is None and len(frame.columns) > 0:
                empty_schema = frame.iloc[:0].copy()
            continue
        frame = frame.dropna(axis=1, how="all")
        if not frame.empty:
            usable_frames.append(frame)
    if usable_frames:
        combined = pd.concat(usable_frames, ignore_index=True)
        return combined.reindex(columns=columns)
    if empty_schema is not None:
        return empty_schema.reset_index(drop=True)
    return pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-id", default=DEFAULT_SNAPSHOT_ID)
    parser.add_argument("--topology-root", type=Path, default=TOPOLOGY_ROOT)
    args = parser.parse_args()

    snapshot_dir = args.topology_root / f"snapshot={args.snapshot_id}"
    outputs = consolidate_and_select(snapshot_dir, args.topology_root)
    print(json.dumps(outputs, indent=2, sort_keys=True))


def consolidate_and_select(snapshot_dir: Path, topology_root: Path) -> dict[str, Any]:
    if not snapshot_dir.exists():
        raise FileNotFoundError(f"Missing snapshot directory: {snapshot_dir}")
    area_inventory = pd.read_parquet(snapshot_dir / "area_inventory.parquet")
    candidates = read_partitions(snapshot_dir / "candidate_parts")
    nodes = read_geo_partitions(snapshot_dir / "electrical_nodes_parts")
    edges = read_geo_partitions(snapshot_dir / "electrical_edges_parts")
    qa = read_partitions(snapshot_dir / "qa_parts")
    statuses = read_partitions(snapshot_dir / "area_status_parts")

    candidates.to_parquet(snapshot_dir / "topology_candidates.parquet")
    nodes.to_parquet(snapshot_dir / "electrical_nodes.parquet")
    edges.to_parquet(snapshot_dir / "electrical_edges.parquet")
    qa.to_parquet(snapshot_dir / "topology_qa_report.parquet")
    statuses.to_parquet(snapshot_dir / "area_status.parquet")

    merged = build_candidate_alternatives(area_inventory, candidates, qa, statuses)
    canonical = select_canonical_candidates(area_inventory, merged, statuses)
    selected_candidate_ids = set(
        canonical["topology_candidate_id"].dropna().astype(str).loc[lambda series: series.ne("")].tolist()
    )
    if selected_candidate_ids and not merged.empty:
        merged["canonical_selected"] = merged["topology_candidate_id"].astype(str).isin(selected_candidate_ids)
        merged["dashboard_visible"] = merged["dashboard_visible"] | merged["canonical_selected"]
    alternatives_path = topology_root / "rehearsal_1000_candidate_alternatives.parquet"
    canonical_parquet_path = topology_root / "rehearsal_1000_canonical_selection.parquet"
    canonical_json_path = topology_root / "rehearsal_1000_canonical_selection.json"
    canonical_md_path = topology_root / "rehearsal_1000_canonical_selection.md"
    merged.to_parquet(alternatives_path)
    canonical.to_parquet(canonical_parquet_path)
    report = build_report(snapshot_dir, canonical, merged, area_inventory, statuses)
    canonical_json_path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    canonical_md_path.write_text(render_markdown(report), encoding="utf-8")
    return {
        "status": "written",
        "snapshot_dir": str(snapshot_dir),
        "consolidated": {
            "topology_candidates": int(len(candidates)),
            "electrical_nodes": int(len(nodes)),
            "electrical_edges": int(len(edges)),
            "topology_qa_report": int(len(qa)),
            "area_status": int(len(statuses)),
        },
        "canonical_selection": str(canonical_parquet_path),
        "canonical_report": str(canonical_json_path),
        "alternatives": str(alternatives_path),
        "summary": report["summary"],
    }


def build_candidate_alternatives(
    area_inventory: pd.DataFrame,
    candidates: pd.DataFrame,
    qa: pd.DataFrame,
    statuses: pd.DataFrame,
) -> pd.DataFrame:
    if candidates.empty:
        return pd.DataFrame(columns=alternative_columns())
    candidate_cols = [
        "topology_candidate_id",
        AREA_ID_COLUMN,
        "candidate_type",
        "generation_stage",
        "production_label_allowed",
        "stress_label_allowed",
        "reinforcement_only",
        "reinforcement_study",
        "review_only",
        "review_required",
        "review_reason",
        "central_dense_caveat",
        "dense_area_caveat",
        "onan_kva_total",
        "candidate_rank",
    ]
    candidate_cols = [col for col in candidate_cols if col in candidates.columns]
    qa_cols = [
        "topology_candidate_id",
        "qa_pass",
        "converged",
        "solver_status",
        "v_min_pu",
        "v_max_pu",
        "line_loading_max_percent",
        "trafo_loading_max_percent",
        "failure_reason",
        "phase4_consumable",
        "label_valid",
        "exclude_from_regression_targets",
        "central_dense_caveat",
        "radial_assumption_validity",
    ]
    qa_cols = [col for col in qa_cols if col in qa.columns]
    merged = candidates[candidate_cols].merge(qa[qa_cols], on="topology_candidate_id", how="left", suffixes=("", "_qa"))
    status_cols = [
        AREA_ID_COLUMN,
        "status_class",
        "production_label_allowed",
        "fallback_representative_ready",
        "stress_or_reinforcement_only",
        "candidate_types_json",
        "failure_reasons_json",
    ]
    status_cols = [col for col in status_cols if col in statuses.columns]
    merged = merged.merge(statuses[status_cols], on=AREA_ID_COLUMN, how="left", suffixes=("", "_area"))
    inventory_cols = [
        AREA_ID_COLUMN,
        "transformer_rating_source",
        "transformer_rating",
        "central_dense_flag",
        "selected_scope_bucket",
        "redaction_missing_data_flags_json",
    ]
    inventory_cols = [col for col in inventory_cols if col in area_inventory.columns]
    merged = merged.merge(area_inventory[inventory_cols], on=AREA_ID_COLUMN, how="left")
    merged["qa_pass"] = bool_series(merged, "qa_pass")
    merged["converged"] = bool_series(merged, "converged")
    merged["reinforcement_only"] = bool_series(merged, "reinforcement_only")
    merged["stress_only"] = bool_series(merged, "stress_label_allowed") | merged["reinforcement_only"]
    merged["production_candidate_family"] = merged["candidate_type"].astype(str).isin(PRODUCTION_CANDIDATE_TYPES)
    merged["fallback_candidate_family"] = merged["candidate_type"].astype(str).isin(FALLBACK_CANDIDATE_TYPES)
    merged["candidate_status"] = merged["status_class"].fillna("unknown").astype(str)
    merged["production_eligible"] = (
        merged["qa_pass"]
        & merged["converged"]
        & merged["candidate_status"].isin(PRODUCTION_STATUS)
        & bool_series(merged, "production_label_allowed")
        & ~merged["reinforcement_only"]
        & ~merged["stress_only"]
        & merged["production_candidate_family"]
    )
    merged["canonical_selected"] = False
    merged["dashboard_visible"] = merged["qa_pass"]
    merged["gnn_pool_eligible"] = merged["production_eligible"]
    merged["caveats"] = merged.apply(candidate_caveats, axis=1)
    merged["stress_score"] = merged.apply(stress_score, axis=1)
    merged["base_voltage_violation"] = merged["failure_reason"].fillna("").astype(str).str.contains("v_min|v_max", case=False)
    merged["base_line_overload"] = merged["failure_reason"].fillna("").astype(str).str.contains("line_loading", case=False)
    merged["base_transformer_overload"] = merged["failure_reason"].fillna("").astype(str).str.contains("trafo_loading|transformer", case=False)
    return merged.reindex(columns=alternative_columns())


def select_canonical_candidates(
    area_inventory: pd.DataFrame,
    alternatives: pd.DataFrame,
    statuses: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    alt = alternatives.copy()
    selected_ids: set[str] = set()
    inventory_by_area = area_inventory.set_index(AREA_ID_COLUMN).to_dict(orient="index")
    status_by_area = statuses.drop_duplicates(AREA_ID_COLUMN).set_index(AREA_ID_COLUMN).to_dict(orient="index")
    selected_area_ids = area_inventory[AREA_ID_COLUMN].astype(str).tolist()
    for area_id in selected_area_ids:
        area_alts = alt[alt[AREA_ID_COLUMN].astype(str).eq(area_id)].copy()
        status = status_by_area.get(area_id, {})
        inventory = inventory_by_area.get(area_id, {})
        if area_alts.empty:
            rows.append(empty_area_selection(area_id, status, inventory))
            continue
        production = area_alts[area_alts["production_eligible"]].copy()
        if not production.empty:
            chosen = rank_candidates(production, production_mode=True).iloc[0].to_dict()
            chosen.update(
                {
                    "final_area_status": "canonical_production",
                    "canonical_role": "production",
                    "production_eligible": True,
                    "stress_dashboard_only": False,
                    "review_required_no_candidate": False,
                }
            )
        else:
            fallback = area_alts[
                area_alts["qa_pass"]
                & area_alts["candidate_status"].isin(FALLBACK_STATUS)
                & area_alts["fallback_candidate_family"]
            ].copy()
            if not fallback.empty:
                chosen = rank_candidates(fallback, production_mode=False).iloc[0].to_dict()
                chosen.update(
                    {
                        "final_area_status": "canonical_fallback",
                        "canonical_role": "fallback_representative",
                        "production_eligible": False,
                        "stress_dashboard_only": False,
                        "review_required_no_candidate": False,
                    }
                )
            else:
                stress = area_alts[area_alts["qa_pass"] & (area_alts["reinforcement_only"] | area_alts["stress_only"])].copy()
                if not stress.empty:
                    chosen = rank_candidates(stress, production_mode=False).iloc[0].to_dict()
                    chosen.update(
                        {
                            "final_area_status": "stress_dashboard_only",
                            "canonical_role": "stress_or_reinforcement_only",
                            "production_eligible": False,
                            "stress_dashboard_only": True,
                            "review_required_no_candidate": False,
                        }
                    )
                else:
                    rows.append(empty_area_selection(area_id, status, inventory))
                    continue
        chosen["canonical_selected"] = True
        chosen["dashboard_visible"] = bool(chosen.get("qa_pass", False))
        chosen["gnn_pool_eligible"] = bool(chosen.get("production_eligible", False))
        rows.append(chosen)
        selected_ids.add(str(chosen.get("topology_candidate_id", "")))
    result = pd.DataFrame(rows)
    if not alt.empty and selected_ids:
        alt.loc[alt["topology_candidate_id"].astype(str).isin(selected_ids), "canonical_selected"] = True
        alt["dashboard_visible"] = alt["dashboard_visible"] | alt["canonical_selected"]
    return result.reindex(columns=canonical_columns())


def rank_candidates(frame: pd.DataFrame, *, production_mode: bool) -> pd.DataFrame:
    ranked = frame.copy()
    ranked["_candidate_type_rank"] = ranked["candidate_type"].map(candidate_type_rank).fillna(99)
    ranked["_caveat_rank"] = ranked["caveats"].map(caveat_severity)
    ranked["_transformer_source_rank"] = ranked["transformer_rating_source"].fillna("").astype(str).map(
        lambda value: TRANSFORMER_SOURCE_RANK.get(value, 8)
    )
    ranked["_review_rank"] = bool_series(ranked, "review_required").astype(int)
    ranked["_voltage_rank"] = bool_series(ranked, "base_voltage_violation").astype(int)
    ranked["_line_rank"] = bool_series(ranked, "base_line_overload").astype(int)
    ranked["_trafo_rank"] = bool_series(ranked, "base_transformer_overload").astype(int)
    sort_cols = [
        "qa_pass",
        "converged",
        "_voltage_rank",
        "_line_rank",
        "_trafo_rank",
        "_caveat_rank",
        "_transformer_source_rank",
        "_review_rank",
        "stress_score",
        "_candidate_type_rank",
        "topology_candidate_id",
    ]
    ascending = [False, False, True, True, True, True, True, True, True, True, True]
    if production_mode:
        ranked["_candidate_type_rank"] = ranked["candidate_type"].map(candidate_type_rank).fillna(99)
    return ranked.sort_values(sort_cols, ascending=ascending, kind="mergesort")


def empty_area_selection(area_id: str, status: dict[str, Any], inventory: dict[str, Any]) -> dict[str, Any]:
    status_class = str(status.get("status_class", "missing_status"))
    return {
        AREA_ID_COLUMN: area_id,
        "topology_candidate_id": "",
        "candidate_type": "",
        "qa_pass": False,
        "converged": False,
        "candidate_status": status_class,
        "final_area_status": "review_required_no_candidate",
        "canonical_role": "none",
        "production_eligible": False,
        "canonical_selected": False,
        "dashboard_visible": False,
        "gnn_pool_eligible": False,
        "stress_only": False,
        "reinforcement_only": False,
        "stress_dashboard_only": False,
        "review_required_no_candidate": True,
        "failure_reason": status.get("failure_reasons_json", ""),
        "caveats": "review_required_no_candidate",
        "transformer_rating_source": inventory.get("transformer_rating_source", ""),
        "transformer_rating": inventory.get("transformer_rating"),
        "v_min_pu": None,
        "v_max_pu": None,
        "line_loading_max_percent": None,
        "trafo_loading_max_percent": None,
        "stress_score": None,
    }


def build_report(
    snapshot_dir: Path,
    canonical: pd.DataFrame,
    alternatives: pd.DataFrame,
    area_inventory: pd.DataFrame,
    statuses: pd.DataFrame,
) -> dict[str, Any]:
    duplicate_counts = canonical[AREA_ID_COLUMN].value_counts()
    production = canonical[canonical["final_area_status"].eq("canonical_production")]
    fallback = canonical[canonical["final_area_status"].eq("canonical_fallback")]
    review = canonical[canonical["final_area_status"].eq("review_required_no_candidate")]
    stress_dashboard = canonical[canonical["final_area_status"].eq("stress_dashboard_only")]
    production_bad = production[~production["qa_pass"].fillna(False)]
    stress_mixed = production[production["reinforcement_only"].fillna(False) | production["stress_only"].fillna(False)]
    return {
        "artifact": "phase39_rehearsal_1000_canonical_selection",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_snapshot_id": snapshot_dir.name.removeprefix("snapshot="),
        "source_snapshot_dir": str(snapshot_dir),
        "summary": {
            "selected_area_count": int(len(area_inventory)),
            "canonical_row_count": int(len(canonical)),
            "unique_area_count": int(canonical[AREA_ID_COLUMN].nunique()),
            "areas_with_exactly_one_final_status": bool(len(canonical) == len(area_inventory) and duplicate_counts.max() == 1),
            "canonical_production_count": int(len(production)),
            "canonical_fallback_count": int(len(fallback)),
            "stress_dashboard_only_count": int(len(stress_dashboard)),
            "review_required_no_candidate_count": int(len(review)),
            "production_candidates_all_qa_pass": bool(production_bad.empty),
            "reinforcement_or_stress_mixed_with_production": bool(not stress_mixed.empty),
            "candidate_alternative_count": int(len(alternatives)),
            "qa_pass_alternative_count": int(alternatives["qa_pass"].fillna(False).sum()) if not alternatives.empty else 0,
            "status_class_counts": statuses["status_class"].value_counts(dropna=False).to_dict()
            if "status_class" in statuses.columns
            else {},
            "canonical_by_candidate_type": canonical["candidate_type"].fillna("").replace("", "none").value_counts().to_dict(),
        },
        "acceptance": {
            "every_selected_area_has_exactly_one_final_area_status": bool(
                len(canonical) == len(area_inventory) and duplicate_counts.max() == 1
            ),
            "every_production_candidate_is_qa_pass": bool(production_bad.empty),
            "reinforcement_stress_not_mixed_with_production": bool(stress_mixed.empty),
            "alternatives_preserved": bool(len(alternatives) > 0),
            "phase4_run": False,
            "gnn_training_run": False,
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    acceptance = report["acceptance"]
    lines = [
        "# Phase 3.9 Rehearsal 1000 Canonical Selection",
        "",
        f"Snapshot: `{report['source_snapshot_id']}`",
        "",
        "## Summary",
        "",
        f"- Selected areas: `{summary['selected_area_count']}`",
        f"- Canonical rows: `{summary['canonical_row_count']}`",
        f"- Canonical production: `{summary['canonical_production_count']}`",
        f"- Canonical fallback: `{summary['canonical_fallback_count']}`",
        f"- Stress dashboard only: `{summary['stress_dashboard_only_count']}`",
        f"- Review required/no candidate: `{summary['review_required_no_candidate_count']}`",
        f"- Alternatives preserved: `{summary['candidate_alternative_count']}`",
        "",
        "## Acceptance",
        "",
    ]
    for key, value in acceptance.items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Canonical Candidate Types", "", "| Candidate type | Count |", "|---|---:|"])
    for candidate_type, count in summary["canonical_by_candidate_type"].items():
        lines.append(f"| `{candidate_type}` | {count} |")
    lines.append("")
    return "\n".join(lines)


def candidate_caveats(row: pd.Series) -> str:
    caveats = []
    if bool_value(row.get("central_dense_caveat")) or bool_value(row.get("central_dense_caveat_qa")):
        caveats.append("central_dense_radial_approximation")
    if bool_value(row.get("review_required")):
        caveats.append("review_required")
    if bool_value(row.get("reinforcement_only")):
        caveats.append("reinforcement_only_not_production")
    if bool_value(row.get("stress_label_allowed")):
        caveats.append("stress_label_allowed_not_production")
    if str(row.get("candidate_status", "")) == "fallback_representative_ready":
        caveats.append("fallback_representative_not_existing_grid_truth")
    if row.get("dense_area_caveat"):
        caveats.append(str(row.get("dense_area_caveat")))
    if not caveats:
        caveats.append("representative_rnm_lite_not_hidden_ukpn_lv_truth")
    return ";".join(sorted(set(caveats)))


def stress_score(row: pd.Series) -> float:
    if not bool_value(row.get("converged")):
        return 1_000_000.0
    v_min = numeric(row.get("v_min_pu"), default=1.0)
    line = numeric(row.get("line_loading_max_percent"), default=0.0)
    trafo = numeric(row.get("trafo_loading_max_percent"), default=0.0)
    voltage_penalty = max(0.0, 1.0 - v_min) * 1000.0
    return round(voltage_penalty + line + trafo, 6)


def caveat_severity(caveats: str) -> int:
    text = str(caveats)
    severity = 0
    for token in ["review_required", "central_dense", "fallback", "stress", "reinforcement"]:
        if token in text:
            severity += 1
    return severity


def candidate_type_rank(candidate_type: str) -> int:
    if candidate_type in PRODUCTION_CANDIDATE_TYPES:
        return PRODUCTION_CANDIDATE_TYPES.index(candidate_type)
    if candidate_type in FALLBACK_CANDIDATE_TYPES:
        return 20 + FALLBACK_CANDIDATE_TYPES.index(candidate_type)
    return 99


def read_partitions(folder: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(folder.glob("*.parquet")):
        try:
            frame = pd.read_parquet(path)
        except Exception:
            continue
        frames.append(frame)
    return concat_nonempty_frames(frames)


def read_geo_partitions(folder: Path) -> gpd.GeoDataFrame:
    frames = []
    crs = None
    for path in sorted(folder.glob("*.parquet")):
        try:
            frame = gpd.read_parquet(path)
        except Exception:
            continue
        if frame.empty:
            continue
        if crs is None and getattr(frame, "crs", None) is not None:
            crs = frame.crs
        frames.append(frame)
    if not frames:
        return gpd.GeoDataFrame()
    combined = concat_nonempty_frames(frames)
    geometry = "geometry" if "geometry" in combined.columns else None
    return gpd.GeoDataFrame(combined, geometry=geometry, crs=crs)


def bool_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(False, index=frame.index, dtype=bool)
    return frame[column].fillna(False).astype(bool)


def bool_value(value: Any) -> bool:
    if value is None or pd.isna(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return bool(value)


def numeric(value: Any, *, default: float) -> float:
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(parsed):
        return default
    return float(parsed)


def alternative_columns() -> list[str]:
    return [
        AREA_ID_COLUMN,
        "topology_candidate_id",
        "candidate_type",
        "qa_pass",
        "converged",
        "candidate_status",
        "production_eligible",
        "canonical_selected",
        "dashboard_visible",
        "gnn_pool_eligible",
        "stress_only",
        "reinforcement_only",
        "failure_reason",
        "caveats",
        "generation_stage",
        "fallback_candidate_family",
        "production_candidate_family",
        "review_required",
        "review_reason",
        "transformer_rating_source",
        "transformer_rating",
        "v_min_pu",
        "v_max_pu",
        "line_loading_max_percent",
        "trafo_loading_max_percent",
        "stress_score",
        "base_voltage_violation",
        "base_line_overload",
        "base_transformer_overload",
    ]


def canonical_columns() -> list[str]:
    return [
        AREA_ID_COLUMN,
        "topology_candidate_id",
        "candidate_type",
        "qa_pass",
        "converged",
        "candidate_status",
        "final_area_status",
        "canonical_role",
        "production_eligible",
        "canonical_selected",
        "dashboard_visible",
        "gnn_pool_eligible",
        "stress_only",
        "reinforcement_only",
        "stress_dashboard_only",
        "review_required_no_candidate",
        "failure_reason",
        "caveats",
        "transformer_rating_source",
        "transformer_rating",
        "v_min_pu",
        "v_max_pu",
        "line_loading_max_percent",
        "trafo_loading_max_percent",
        "stress_score",
    ]


if __name__ == "__main__":
    main()
