"""Build the Final Twin advisory snapshot bridge manifest.

The bridge is intentionally exact-only: it maps dashboard V3 scenario IDs to
advisory runtime sequence IDs only when the advisory training manifest contains
the same full scenario_id. It never invents snapshot IDs.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DASHBOARD_SCENARIO_INDEX = PROJECT_ROOT / "dashboard/public/data/final-twin-v3/scenario_index.json"
DEFAULT_ADVISORY_MANIFEST = (
    PROJECT_ROOT
    / "data/digital_twin_outputs/training_datasets/v3_empirical_balanced_plus_older_v3/latest_balanced_training_dataset.json"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "data/project_intelligence/final_twin_advisory_snapshot_bridge.json"


def safe_region_key(area_id: str) -> str:
    return str(area_id or "unknown").replace(":", "_").replace("_LPN_", "_LPN-")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def normalized_dashboard_rows(path: Path) -> list[dict[str, Any]]:
    rows = load_json(path)
    result = []
    for row in rows:
        scenario_id = str(row.get("scenario_id") or "").strip()
        secondary_area_id = str(row.get("secondary_area_id") or row.get("ukpn_region_id") or "").strip()
        if not scenario_id:
            continue
        result.append({
            "scenario_id": scenario_id,
            "secondary_area_id": secondary_area_id,
            "region_key": str(row.get("region_key") or safe_region_key(secondary_area_id)),
            "scenario_family": row.get("scenario_family") or row.get("scenario_name"),
            "overall_tier": row.get("overall_tier") or row.get("primary_class"),
        })
    return result


def advisory_sequence_rows(manifest_path: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    manifest = load_json(manifest_path)
    sequence_manifest = Path(manifest["balanced_temporal_sequence_manifest"])
    if not sequence_manifest.is_absolute():
        sequence_manifest = manifest_path.parent / sequence_manifest
    frame = pd.read_parquet(sequence_manifest)
    if "expected_steps" in frame.columns:
        frame = frame[frame["expected_steps"].fillna(48).astype(int) == 48]
    if "step_count" in frame.columns:
        frame = frame[frame["step_count"].fillna(48).astype(int) == 48]
    if "sequence_valid_for_training" in frame.columns:
        frame = frame[frame["sequence_valid_for_training"].fillna(False).astype(bool)]
    frame = frame.copy()
    frame["scenario_id"] = frame["scenario_id"].astype(str)
    frame["secondary_area_id"] = frame["secondary_area_id"].astype(str)
    frame["sequence_id"] = frame["sequence_id"].astype(str)
    return manifest, frame


def build_bridge(
    dashboard_rows: list[dict[str, Any]],
    manifest: dict[str, Any],
    sequence_frame: pd.DataFrame,
    advisory_manifest_path: Path,
) -> dict[str, Any]:
    sequence_by_scenario: dict[str, dict[str, Any]] = {}
    duplicate_scenarios: set[str] = set()
    try:
        source_manifest_path = str(advisory_manifest_path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        source_manifest_path = str(advisory_manifest_path.resolve())
    for row in sequence_frame.to_dict(orient="records"):
        scenario_id = str(row.get("scenario_id") or "")
        if scenario_id in sequence_by_scenario:
            duplicate_scenarios.add(scenario_id)
            continue
        sequence_by_scenario[scenario_id] = row

    mappings = []
    unmatched = []
    for row in dashboard_rows:
        scenario_id = row["scenario_id"]
        sequence = sequence_by_scenario.get(scenario_id)
        if not sequence or scenario_id in duplicate_scenarios:
            unmatched.append({
                "secondary_area_id": row.get("secondary_area_id"),
                "region_key": row.get("region_key"),
                "scenario_id": scenario_id,
                "scenario_family": row.get("scenario_family"),
                "match_status": "duplicate_sequence_id" if scenario_id in duplicate_scenarios else "missing_exact_scenario_id",
                "safe_for_live_advisory": False,
            })
            continue
        secondary_area_id = str(sequence.get("secondary_area_id") or row.get("secondary_area_id") or "")
        mappings.append({
            "secondary_area_id": secondary_area_id,
            "region_key": row.get("region_key") or safe_region_key(secondary_area_id),
            "scenario_id": scenario_id,
            "scenario_family": sequence.get("scenario_family") or row.get("scenario_family"),
            "snapshot_id": str(sequence.get("sequence_id")),
            "sequence_id": str(sequence.get("sequence_id")),
            "source_kind": "advisory_training_sequence_manifest",
            "source_manifest": manifest.get("dataset_name") or "unknown_advisory_manifest",
            "match_status": "exact",
            "safe_for_live_advisory": True,
        })

    return {
        "bridge_version": "final_twin_advisory_snapshot_bridge_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dashboard_scenario_count": len(dashboard_rows),
        "advisory_sequence_count": int(len(sequence_frame)),
        "exact_mapping_count": len(mappings),
        "unmatched_count": len(unmatched),
        "source_manifest_path": source_manifest_path,
        "mappings": mappings,
        "unmatched": unmatched,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dashboard-scenario-index", type=Path, default=DEFAULT_DASHBOARD_SCENARIO_INDEX)
    parser.add_argument("--advisory-manifest", type=Path, default=DEFAULT_ADVISORY_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    dashboard_rows = normalized_dashboard_rows(args.dashboard_scenario_index)
    manifest, sequence_frame = advisory_sequence_rows(args.advisory_manifest)
    bridge = build_bridge(dashboard_rows, manifest, sequence_frame, args.advisory_manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bridge, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")
    print(f"exact mappings: {bridge['exact_mapping_count']} / {bridge['dashboard_scenario_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
