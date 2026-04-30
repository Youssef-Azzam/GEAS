"""Build the Phase 3.9 full-scope London/EV-boundary area inventory.

This script is intentionally read-only with respect to topology snapshots. It
does not generate candidates. It creates the area inventory required before the
checkpointed full-scope runner is allowed to process any secondary area.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase3_9.config import Phase39Config, load_phase39_config


AREA_ID_COLUMN = "secondary_area_id"
DEFAULT_SOURCE_SNAPSHOT_ID = "phase39_4_high_ev_repair_010"
HIGH_EV_PUBLIC_COUNT_THRESHOLD = 10
NO_EV_CONTROL_SAMPLE_LIMIT = 500


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--source-snapshot-id", default=DEFAULT_SOURCE_SNAPSHOT_ID)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("implementation_root") / "topology" / "phase3_9",
    )
    args = parser.parse_args()

    config = load_phase39_config(args.config)
    source_snapshot_dir = config.snapshot_root / f"snapshot={args.source_snapshot_id}"
    output_root = _resolve_path(args.output_root, config.project_root)
    inventory = build_inventory(config, source_snapshot_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / "full_scope_area_inventory.json"
    md_path = output_root / "full_scope_area_inventory.md"
    _write_json(json_path, inventory)
    md_path.write_text(render_inventory_markdown(inventory), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "written",
                "json_path": str(json_path),
                "md_path": str(md_path),
                "area_count": inventory["summary"]["area_count"],
                "scope_counts": inventory["summary"]["scope_counts"],
            },
            indent=2,
            sort_keys=True,
        )
    )


def build_inventory(config: Phase39Config, source_snapshot_dir: Path) -> dict[str, Any]:
    containers_path = source_snapshot_dir / "secondary_area_containers.parquet"
    if not containers_path.exists():
        raise FileNotFoundError(f"Missing secondary-area containers: {containers_path}")

    containers = pd.read_parquet(containers_path)
    containers[AREA_ID_COLUMN] = containers[AREA_ID_COLUMN].astype(str)
    qa_history = collect_previous_qa_history(config.snapshot_root)
    small_expansion_area_ids = collect_small_expansion_area_ids(config.implementation_root)
    high_ev_history_area_ids = collect_high_ev_history_area_ids(config.snapshot_root, config.implementation_root)
    no_ev_control_area_ids = select_no_ev_control_sample(containers)
    public_ev_area_mask = _num_series(containers, "public_ev_count").gt(0)
    ev_primary_feeders = set(
        containers.loc[public_ev_area_mask, "primary_feeder_id"].dropna().astype(str)
        if "primary_feeder_id" in containers.columns
        else []
    )

    records: list[dict[str, Any]] = []
    scope_counter: Counter[str] = Counter()
    selected_scope_counter: Counter[str] = Counter()

    for row in containers.itertuples(index=False):
        record = build_area_record(
            row,
            qa_history,
            small_expansion_area_ids,
            high_ev_history_area_ids,
            no_ev_control_area_ids,
            ev_primary_feeders,
        )
        records.append(record)
        for bucket in record["scope_buckets"]:
            scope_counter[bucket] += 1
        selected_scope_counter[record["selected_scope_bucket"]] += 1

    summary = build_summary(config, source_snapshot_dir, records, scope_counter, selected_scope_counter)
    return {
        "artifact": "phase39_full_scope_area_inventory",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_snapshot_id": source_snapshot_dir.name.removeprefix("snapshot="),
        "source_snapshot_dir": str(source_snapshot_dir),
        "truth_statement": (
            "Representative RNM-lite coverage inventory. It does not assert exact hidden UKPN LV cable truth."
        ),
        "scope_definitions": {
            "all_london_lpn_secondary_areas": "Every secondary area in the Phase 3.9 London/LPN container table.",
            "public_ev_boundary_areas": "Areas with one or more assigned public EV station/load points.",
            "public_ev_plus_buffer_control_areas": (
                "No-public-EV areas sharing a primary feeder with public-EV areas; used as local controls."
            ),
            "no_ev_control_sample": (
                f"Deterministic no-public-EV control sample capped at {NO_EV_CONTROL_SAMPLE_LIMIT} areas."
            ),
            "central_dense_review_areas": "Areas carrying central/dense or meshed-radial review caveats.",
            "high_ev_reinforcement_areas": (
                f"Areas with public_ev_count >= {HIGH_EV_PUBLIC_COUNT_THRESHOLD} or prior high-EV repair/failure history."
            ),
        },
        "summary": summary,
        "areas": records,
    }


def build_area_record(
    row: Any,
    qa_history: dict[str, dict[str, Any]],
    small_expansion_area_ids: set[str],
    high_ev_history_area_ids: set[str],
    no_ev_control_area_ids: set[str],
    ev_primary_feeders: set[str],
) -> dict[str, Any]:
    area_id = str(getattr(row, AREA_ID_COLUMN))
    public_ev_count = int(_num_value(getattr(row, "public_ev_count", 0), 0))
    depot_count = int(_num_value(getattr(row, "depot_count", 0), 0))
    central_dense = bool(getattr(row, "central_london_like", False)) or bool(
        getattr(row, "meshed_lv_required_review", False)
    )
    primary_feeder_id = _text(getattr(row, "primary_feeder_id", ""))
    is_buffer_control = public_ev_count == 0 and primary_feeder_id in ev_primary_feeders and primary_feeder_id != ""
    is_high_ev = public_ev_count >= HIGH_EV_PUBLIC_COUNT_THRESHOLD or area_id in high_ev_history_area_ids
    buckets = ["all_london_lpn_secondary_areas"]
    if public_ev_count > 0:
        buckets.append("public_ev_boundary_areas")
    if is_buffer_control:
        buckets.append("public_ev_plus_buffer_control_areas")
    if area_id in no_ev_control_area_ids:
        buckets.append("no_ev_control_sample")
    if central_dense:
        buckets.append("central_dense_review_areas")
    if is_high_ev:
        buckets.append("high_ev_reinforcement_areas")

    previous = qa_history.get(area_id, empty_qa_history())
    flags = build_redaction_missing_flags(row)
    return {
        "secondary_area_id": area_id,
        "public_ev_count": public_ev_count,
        "depot_count": depot_count,
        "customer_count": _nullable_num(getattr(row, "customer_count", None)),
        "building_count": _nullable_num(getattr(row, "building_count", None)),
        "uprn_count": _nullable_num(getattr(row, "uprn_count", None)),
        "transformer_rating": _nullable_num(getattr(row, "onan_kva_total", None)),
        "transformer_rating_source": _text(
            getattr(row, "transformer_rating_source", getattr(row, "onan_kva_source", ""))
        ),
        "central_dense_flag": central_dense,
        "central_london_like": bool(getattr(row, "central_london_like", False)),
        "meshed_lv_required_review": bool(getattr(row, "meshed_lv_required_review", False)),
        "redaction_missing_data_flags": flags,
        "previous_qa_history": previous,
        "previous_small_expansion_selected": area_id in small_expansion_area_ids,
        "scope_buckets": buckets,
        "selected_scope_bucket": select_primary_scope_bucket(buckets),
        "primary_feeder_id": primary_feeder_id,
        "secondary_site_id": _text(getattr(row, "secondary_site_id", "")),
        "utilisation_band": _text(getattr(row, "utilisation_band", "")),
        "urban_density_class": _text(getattr(row, "urban_density_class", "unknown")),
        "radial_assumption_validity": _text(getattr(row, "radial_assumption_validity", "")),
        "review_required": bool(getattr(row, "review_required", False)),
        "review_reason": _text(getattr(row, "review_reason", "")),
        "data_quality_score": _nullable_num(getattr(row, "data_quality_score", None)),
    }


def select_primary_scope_bucket(buckets: list[str]) -> str:
    priority = [
        "high_ev_reinforcement_areas",
        "central_dense_review_areas",
        "public_ev_boundary_areas",
        "public_ev_plus_buffer_control_areas",
        "no_ev_control_sample",
        "all_london_lpn_secondary_areas",
    ]
    for bucket in priority:
        if bucket in buckets:
            return bucket
    return "all_london_lpn_secondary_areas"


def build_redaction_missing_flags(row: Any) -> list[str]:
    flags: list[str] = []
    if bool(getattr(row, "redacted_site_risk", False)):
        flags.append("redacted_site_risk")
    if bool(getattr(row, "redacted_or_missing_source", False)):
        flags.append("redacted_or_missing_source")
    if _nullable_num(getattr(row, "customer_count", None)) is None:
        flags.append("missing_customer_count")
    rating = _nullable_num(getattr(row, "onan_kva_total", None))
    if rating is None:
        flags.append("missing_transformer_rating")
    elif rating <= 0:
        flags.append("invalid_zero_transformer_rating")
    source = _text(getattr(row, "transformer_rating_source", getattr(row, "onan_kva_source", ""))).lower()
    if source in {"", "missing", "unknown", "redacted"}:
        flags.append("missing_transformer_rating_source")
    if bool(getattr(row, "multi_transformer_site_flag", False)):
        flags.append("multi_transformer_site")
    return sorted(set(flags))


def collect_previous_qa_history(snapshot_root: Path) -> dict[str, dict[str, Any]]:
    rows: list[pd.DataFrame] = []
    for snapshot_dir in sorted(path for path in snapshot_root.glob("snapshot=*") if path.is_dir()):
        candidates_path = snapshot_dir / "topology_candidates.parquet"
        qa_path = snapshot_dir / "base_powerflow_results.parquet"
        if not candidates_path.exists() or not qa_path.exists():
            continue
        try:
            candidates = pd.read_parquet(candidates_path)
            qa = pd.read_parquet(qa_path)
        except Exception:
            continue
        if "topology_candidate_id" not in candidates.columns or "topology_candidate_id" not in qa.columns:
            continue
        keep_cols = [
            col
            for col in [
                "topology_candidate_id",
                AREA_ID_COLUMN,
                "candidate_type",
                "production_label_allowed",
                "stress_label_allowed",
                "reinforcement_study",
            ]
            if col in candidates.columns
        ]
        merged = qa.merge(candidates[keep_cols], on="topology_candidate_id", how="left", suffixes=("", "_candidate"))
        if AREA_ID_COLUMN not in merged.columns and f"{AREA_ID_COLUMN}_candidate" in merged.columns:
            merged[AREA_ID_COLUMN] = merged[f"{AREA_ID_COLUMN}_candidate"]
        merged["source_snapshot_id"] = snapshot_dir.name.removeprefix("snapshot=")
        rows.append(merged)
    if not rows:
        return {}

    combined = pd.concat(rows, ignore_index=True)
    combined[AREA_ID_COLUMN] = combined[AREA_ID_COLUMN].astype(str)
    combined["qa_pass"] = combined.get("qa_pass", False).fillna(False).astype(bool)
    history: dict[str, dict[str, Any]] = {}
    for area_id, group in combined.groupby(AREA_ID_COLUMN):
        qa_pass = group[group["qa_pass"]]
        qa_fail = group[~group["qa_pass"]]
        failure_reasons = sorted(
            {
                str(value)
                for value in qa_fail.get("failure_reason", pd.Series(dtype=object)).dropna().astype(str)
                if value and value != "nan"
            }
        )
        history[str(area_id)] = {
            "snapshots_seen": sorted(group["source_snapshot_id"].dropna().astype(str).unique().tolist()),
            "candidate_count": int(len(group)),
            "qa_pass_count": int(len(qa_pass)),
            "qa_fail_count": int(len(qa_fail)),
            "production_qa_pass_count": int(_bool_column(qa_pass, "production_label_allowed").sum()),
            "stress_qa_pass_count": int(_bool_column(qa_pass, "stress_label_allowed").sum()),
            "qa_pass_candidate_types": sorted(
                qa_pass.get("candidate_type", pd.Series(dtype=object)).dropna().astype(str).unique().tolist()
            ),
            "failure_reasons": failure_reasons,
        }
    return history


def empty_qa_history() -> dict[str, Any]:
    return {
        "snapshots_seen": [],
        "candidate_count": 0,
        "qa_pass_count": 0,
        "qa_fail_count": 0,
        "production_qa_pass_count": 0,
        "stress_qa_pass_count": 0,
        "qa_pass_candidate_types": [],
        "failure_reasons": [],
    }


def collect_small_expansion_area_ids(implementation_root: Path) -> set[str]:
    path = implementation_root / "label_bank" / "phase39_small_expansion_design.json"
    if not path.exists():
        return set()
    payload = _read_json(path)
    area_ids = set(payload.get("selected_secondary_area_ids", []) or [])
    for item in payload.get("selected_areas", []) or []:
        if isinstance(item, dict) and item.get(AREA_ID_COLUMN):
            area_ids.add(str(item[AREA_ID_COLUMN]))
    return {str(value) for value in area_ids}


def collect_high_ev_history_area_ids(snapshot_root: Path, implementation_root: Path) -> set[str]:
    area_ids: set[str] = set()
    diagnosis = _read_json(snapshot_root / "high_ev_failure_diagnosis.json")
    for item in diagnosis.get("area_summaries", []) or []:
        if isinstance(item, dict) and item.get(AREA_ID_COLUMN):
            area_ids.add(str(item[AREA_ID_COLUMN]))
    repair_snapshot = snapshot_root / "snapshot=phase39_4_high_ev_repair_010" / "topology_candidates.parquet"
    if repair_snapshot.exists():
        try:
            candidates = pd.read_parquet(repair_snapshot)
            if AREA_ID_COLUMN in candidates.columns:
                area_ids.update(candidates[AREA_ID_COLUMN].dropna().astype(str).unique().tolist())
        except Exception:
            pass
    # Keep the argument used; this also makes it easy to add future high-EV artifacts here.
    _ = implementation_root
    return area_ids


def select_no_ev_control_sample(containers: pd.DataFrame) -> set[str]:
    public_ev = _num_series(containers, "public_ev_count")
    no_ev = containers.loc[public_ev.eq(0), [AREA_ID_COLUMN]].copy()
    if no_ev.empty:
        return set()
    no_ev["_stable_rank"] = no_ev[AREA_ID_COLUMN].astype(str).map(_stable_rank)
    selected = no_ev.sort_values("_stable_rank").head(NO_EV_CONTROL_SAMPLE_LIMIT)
    return set(selected[AREA_ID_COLUMN].astype(str).tolist())


def build_summary(
    config: Phase39Config,
    source_snapshot_dir: Path,
    records: list[dict[str, Any]],
    scope_counter: Counter[str],
    selected_scope_counter: Counter[str],
) -> dict[str, Any]:
    qa_pass_areas = sum(1 for item in records if item["previous_qa_history"]["qa_pass_count"] > 0)
    public_ev_areas = sum(1 for item in records if int(item["public_ev_count"]) > 0)
    public_ev_qa_pass_areas = sum(
        1 for item in records if int(item["public_ev_count"]) > 0 and item["previous_qa_history"]["qa_pass_count"] > 0
    )
    return {
        "area_count": len(records),
        "scope_counts": dict(sorted(scope_counter.items())),
        "selected_scope_counts": dict(sorted(selected_scope_counter.items())),
        "public_ev_area_count": public_ev_areas,
        "depot_area_count": sum(1 for item in records if int(item["depot_count"]) > 0),
        "central_dense_review_area_count": scope_counter.get("central_dense_review_areas", 0),
        "high_ev_reinforcement_area_count": scope_counter.get("high_ev_reinforcement_areas", 0),
        "areas_with_previous_qa_pass": qa_pass_areas,
        "public_ev_areas_with_previous_qa_pass": public_ev_qa_pass_areas,
        "source_containers_path": str(source_snapshot_dir / "secondary_area_containers.parquet"),
        "london_boundary_path": str(config.required_inputs["london_boundary"].path)
        if "london_boundary" in config.required_inputs
        else "",
    }


def render_inventory_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# Phase 3.9 Full-Scope Area Inventory",
        "",
        f"Created: `{payload['created_at_utc']}`",
        "",
        payload["truth_statement"],
        "",
        "## Summary",
        "",
        f"- Source snapshot: `{payload['source_snapshot_id']}`",
        f"- Area count: `{summary['area_count']}`",
        f"- Public-EV areas: `{summary['public_ev_area_count']}`",
        f"- Depot areas: `{summary['depot_area_count']}`",
        f"- Central/dense review areas: `{summary['central_dense_review_area_count']}`",
        f"- High-EV reinforcement areas: `{summary['high_ev_reinforcement_area_count']}`",
        f"- Areas with previous QA-pass history: `{summary['areas_with_previous_qa_pass']}`",
        f"- Public-EV areas with previous QA-pass history: `{summary['public_ev_areas_with_previous_qa_pass']}`",
        "",
        "## Scope Counts",
        "",
        "| Scope | Area count |",
        "|---|---:|",
    ]
    for scope, count in summary["scope_counts"].items():
        lines.append(f"| `{scope}` | {count} |")
    lines.extend(
        [
            "",
            "## Selected Primary Bucket Counts",
            "",
            "| Selected bucket | Area count |",
            "|---|---:|",
        ]
    )
    for scope, count in summary["selected_scope_counts"].items():
        lines.append(f"| `{scope}` | {count} |")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- This inventory is a prerequisite only; it does not run candidate generation.",
            "- Areas can belong to multiple scope buckets. `selected_scope_bucket` is a priority label for batching/reporting.",
            "- `public_ev_plus_buffer_control_areas` uses shared primary feeder membership as the non-OS-API local control proxy.",
            "- The complete per-area inventory is in `full_scope_area_inventory.json`.",
            "",
            "## Example Areas",
            "",
            "| Secondary area | Bucket | Public EV | Depot | Transformer kVA | Prior QA-pass | Flags |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    example_areas = sorted(
        payload["areas"],
        key=lambda item: (
            item["selected_scope_bucket"] != "public_ev_boundary_areas",
            item["selected_scope_bucket"],
            item["secondary_area_id"],
        ),
    )[:15]
    for item in example_areas:
        flags = ", ".join(item["redaction_missing_data_flags"]) or ""
        rating = item["transformer_rating"] if item["transformer_rating"] is not None else ""
        lines.append(
            "| `{secondary_area_id}` | `{bucket}` | {ev} | {depot} | {rating} | {qa} | {flags} |".format(
                secondary_area_id=item["secondary_area_id"],
                bucket=item["selected_scope_bucket"],
                ev=item["public_ev_count"],
                depot=item["depot_count"],
                rating=rating,
                qa=item["previous_qa_history"]["qa_pass_count"],
                flags=flags,
            )
        )
    lines.append("")
    return "\n".join(lines)


def _num_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(0, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").fillna(0)


def _bool_column(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(False, index=frame.index, dtype=bool)
    return frame[column].fillna(False).astype(bool)


def _nullable_num(value: Any) -> float | None:
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(parsed):
        return None
    return float(parsed)


def _num_value(value: Any, default: float) -> float:
    parsed = _nullable_num(value)
    return default if parsed is None else parsed


def _text(value: Any) -> str:
    if value is None:
        return ""
    if pd.isna(value):
        return ""
    return str(value)


def _stable_rank(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:12], 16)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _resolve_path(path: Path, root: Path) -> Path:
    return path if path.is_absolute() else root / path


if __name__ == "__main__":
    main()
