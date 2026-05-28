"""Build validated, area-held-out scenario views for final advisory training."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = ROOT / "data/project_intelligence/final_twin_clean_scenario_policy.json"
DEFAULT_JSON = ROOT / "data/project_intelligence/final_model_training_views_report.json"
DEFAULT_CSV = ROOT / "data/project_intelligence/final_model_training_views.csv"
DEFAULT_VIEW_DIR = ROOT / "data/project_intelligence/final_model_training_views"
SPLIT_SALT = "final-model-stack-v1"
VALID_CLASSES = {"SAFE", "NEAR", "VIOLATION"}
TRAINABLE_COVERAGE = {"support_backed", "support_partial", "opf_proxy_control"}
VIEW_NAMES = (
    "production_proxy_clean",
    "stress_training_clean",
    "boundary_near_boost",
    "deployment_screening_combined",
)


def sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def area_split(area_id: str, *, salt: str = SPLIT_SALT) -> str:
    bucket = int(hashlib.sha256(f"{salt}:{area_id}".encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 80:
        return "validation"
    if bucket < 90:
        return "calibration"
    return "test"


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def validate_policy_record(row: dict[str, Any]) -> tuple[bool, str | None]:
    if not row.get("scenario_id"):
        return False, "scenario_id_missing"
    if not (row.get("secondary_area_id") or row.get("region_key")):
        return False, "secondary_area_id_missing"
    if str(row.get("primary_class") or "").upper() not in VALID_CLASSES:
        return False, "unsupported_primary_class"
    if str(row.get("coverage_status") or "") not in TRAINABLE_COVERAGE:
        return False, "training_payload_unavailable"
    if not _finite(row.get("v_min_pu")):
        return False, "v_min_non_finite"
    if not _finite(row.get("max_loading_percent")):
        return False, "max_loading_non_finite"
    if not _finite(row.get("stress_max")):
        return False, "stress_non_finite"
    return True, None


def memberships(row: dict[str, Any]) -> list[str]:
    valid, _reason = validate_policy_record(row)
    if not valid:
        return []
    primary_class = str(row.get("primary_class") or "").upper()
    family_type = str(row.get("family_type") or "").lower()
    views: list[str] = []
    if row.get("dashboard_primary") and family_type == "production":
        views.append("production_proxy_clean")
    if primary_class in {"NEAR", "VIOLATION"} or float(row.get("stress_max") or 0.0) > 0.0:
        views.append("stress_training_clean")
    if family_type in {"boundary", "active_learning"}:
        views.append("boundary_near_boost")
    if row.get("dashboard_primary") or row.get("live_advisory_ready") or row.get("opf_bridge_candidate"):
        views.append("deployment_screening_combined")
    return views


def sample_weight(row: dict[str, Any], views: list[str]) -> float:
    primary_class = str(row.get("primary_class") or "").upper()
    weight = 1.0
    if primary_class == "NEAR":
        weight += 2.0
    elif primary_class == "VIOLATION":
        weight += 1.0
    if "boundary_near_boost" in views:
        weight += 1.0
    if row.get("live_advisory_ready"):
        weight += 0.5
    if row.get("opf_bridge_candidate"):
        weight += 0.5
    return weight


def _training_record(row: dict[str, Any], views: list[str]) -> dict[str, Any]:
    area_id = str(row.get("secondary_area_id") or row.get("region_key"))
    family_type = str(row.get("family_type") or "").lower()
    primary_class = str(row.get("primary_class") or "").upper()
    v_min = float(row["v_min_pu"])
    max_loading = float(row["max_loading_percent"])
    stress = float(row["stress_max"])
    synthetic_stress = family_type in {"boundary", "active_learning"} or "synthetic" in str(row.get("scenario_id")).lower()
    physical_extreme = not synthetic_stress and (v_min < 0.95 or max_loading > 100.0)
    return {
        "scenario_id": str(row["scenario_id"]),
        "secondary_area_id": area_id,
        "scenario_family": row.get("scenario_family"),
        "family_type": family_type,
        "primary_class": primary_class,
        "coverage_status": row.get("coverage_status"),
        "scenario_truth_status": row.get("scenario_truth_status"),
        "views": views,
        "split": area_split(area_id),
        "split_salt": SPLIT_SALT,
        "sample_weight": sample_weight(row, views),
        "synthetic_stress": synthetic_stress,
        "physical_extreme": physical_extreme,
        "production_proxy": family_type == "production",
        "v_min_pu": v_min,
        "max_loading_percent": max_loading,
        "stress_max": stress,
        "ev_station_count": int(row.get("ev_station_count") or 0),
        "live_advisory_ready": bool(row.get("live_advisory_ready")),
        "opf_bridge_candidate": bool(row.get("opf_bridge_candidate")),
        "dashboard_primary": bool(row.get("dashboard_primary")),
    }


def build(policy_path: Path) -> dict[str, Any]:
    payload = json.loads(policy_path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("records"), list):
        raise ValueError("clean scenario policy must contain a records list")

    records: list[dict[str, Any]] = []
    excluded = Counter()
    for row in payload["records"]:
        valid, reason = validate_policy_record(row)
        if not valid:
            excluded[str(reason)] += 1
            continue
        views = memberships(row)
        if not views:
            excluded["valid_but_outside_requested_views"] += 1
            continue
        records.append(_training_record(row, views))

    if not records:
        raise ValueError("no valid records were selected for final model training")

    split_areas: dict[str, set[str]] = {
        "train": set(),
        "validation": set(),
        "calibration": set(),
        "test": set(),
    }
    for row in records:
        split_areas[row["split"]].add(row["secondary_area_id"])
    overlaps = {
        f"{left}_{right}": sorted(split_areas[left] & split_areas[right])[:20]
        for index, left in enumerate(split_areas)
        for right in list(split_areas)[index + 1 :]
        if split_areas[left] & split_areas[right]
    }
    canonical_records = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    view_counts = Counter(view for row in records for view in row["views"])
    return {
        "schema_version": "final_twin.final_model_training_views.v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_policy": str(policy_path.relative_to(ROOT)) if policy_path.is_relative_to(ROOT) else str(policy_path),
        "source_policy_hash": sha256_file(policy_path),
        "area_split_strategy": "area_held_out_sha256_70_10_10_10",
        "split_salt": SPLIT_SALT,
        "leakage_detected": bool(overlaps),
        "leaking_area_examples": overlaps,
        "records_hash": "sha256:" + hashlib.sha256(canonical_records).hexdigest(),
        "validation": {
            "required_classes": sorted(VALID_CLASSES),
            "trainable_coverage": sorted(TRAINABLE_COVERAGE),
            "excluded_counts": dict(sorted(excluded.items())),
        },
        "summary": {
            "scenario_count": len(records),
            "view_counts": dict(sorted(view_counts.items())),
            "class_counts": dict(sorted(Counter(row["primary_class"] for row in records).items())),
            "split_scenario_counts": dict(sorted(Counter(row["split"] for row in records).items())),
            "split_area_counts": {key: len(value) for key, value in split_areas.items()},
            "synthetic_stress_count": sum(bool(row["synthetic_stress"]) for row in records),
            "physical_extreme_count": sum(bool(row["physical_extreme"]) for row in records),
        },
        "records": records,
    }


def write_outputs(output: dict[str, Any], json_output: Path, csv_output: Path, view_dir: Path) -> None:
    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    frame = pd.DataFrame(output["records"])
    csv_frame = frame.copy()
    csv_frame["views"] = csv_frame["views"].map(lambda values: ";".join(values))
    csv_frame.to_csv(csv_output, index=False)
    view_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, dict[str, Any]] = {}
    for view_name in VIEW_NAMES:
        view_frame = frame[frame["views"].map(lambda values: view_name in values)].copy()
        parquet_path = view_dir / f"{view_name}.parquet"
        csv_path = view_dir / f"{view_name}.csv"
        view_csv = view_frame.copy()
        view_csv["views"] = view_csv["views"].map(lambda values: ";".join(values))
        view_csv.to_csv(csv_path, index=False)
        view_frame["views"] = view_frame["views"].map(lambda values: json.dumps(values))
        view_frame.to_parquet(parquet_path, index=False)
        artifacts[view_name] = {
            "row_count": int(len(view_frame)),
            "csv": str(csv_path.relative_to(ROOT)) if csv_path.is_relative_to(ROOT) else str(csv_path),
            "csv_hash": sha256_file(csv_path),
            "parquet": str(parquet_path.relative_to(ROOT)) if parquet_path.is_relative_to(ROOT) else str(parquet_path),
            "parquet_hash": sha256_file(parquet_path),
        }
    output["view_artifacts"] = artifacts
    json_output.write_text(json.dumps(output, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--csv-output", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--view-dir", type=Path, default=DEFAULT_VIEW_DIR)
    args = parser.parse_args()
    output = build(args.policy)
    write_outputs(output, args.json_output, args.csv_output, args.view_dir)
    print(json.dumps(output["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
