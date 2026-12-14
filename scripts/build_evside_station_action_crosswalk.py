"""Build an auditable EV-side action-to-dashboard station crosswalk."""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ACTION_CATALOG = ROOT / "outputs/evside_feeder_rl/feeder_ev_action_catalog.parquet"
DEFAULT_STATION_ASSETS = ROOT / "dashboard/public/data/final-twin-v3/regions"
DEFAULT_OUTPUT = ROOT / "data/project_intelligence/final_twin_evside_action_crosswalk.csv"
DEFAULT_REPORT = ROOT / "data/project_intelligence/final_twin_evside_action_crosswalk_report.json"


def build_action_crosswalk(
    *,
    action_catalog_path: Path,
    station_assets_root: Path,
    output_path: Path,
    report_path: Path | None = None,
) -> dict[str, Any]:
    actions = pd.read_parquet(action_catalog_path)
    assets = _load_assets(station_assets_root)
    rows: list[dict[str, Any]] = []
    for action in actions.to_dict("records"):
        match, status, confidence = _resolve_action(action, assets)
        rows.append(
            {
                "evside_action_id": _text(action.get("station_id")),
                "dashboard_station_id": None if match is None else match["station_id"],
                "dashboard_asset_id": None if match is None else match.get("asset_id"),
                "area_id": _text(action.get("secondary_area_id")),
                "node_id": _text(action.get("node_id")),
                "demand_point_id": _text(action.get("demand_point_id")),
                "connector_type": _text(action.get("connector_type")),
                "capacity_kw": _number(action.get("public_ev_capacity_kw") or action.get("charger_kw")),
                "confidence": confidence,
                "join_status": status,
                "source_system": _text(action.get("source_system")),
            }
        )
    frame = pd.DataFrame(rows).sort_values(["area_id", "evside_action_id"], kind="stable")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    matched = frame["dashboard_station_id"].notna()
    report = {
        "schema_version": "final_twin.evside_action_crosswalk.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "action_catalog": str(action_catalog_path),
        "station_assets_root": str(station_assets_root),
        "output": str(output_path),
        "action_count": int(len(frame)),
        "matched_count": int(matched.sum()),
        "unmatched_count": int((~matched).sum()),
        "join_status_counts": {
            str(key): int(value)
            for key, value in frame["join_status"].value_counts(dropna=False).to_dict().items()
        },
        "truth_boundary": "Only deterministic area/station, asset, node, or unique <=50m coordinate matches are accepted.",
    }
    resolved_report = report_path or output_path.with_name(f"{output_path.stem}_report.json")
    resolved_report.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def _load_assets(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("*/assets.json")):
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        source = payload if isinstance(payload, list) else payload.get("assets", [])
        for row in source:
            station_id = _text(row.get("station_id") or row.get("asset_id"))
            asset_type = str(row.get("asset_type") or row.get("node_type") or "").lower()
            if station_id and ("ev" in asset_type or row.get("station_id")):
                rows.append({**row, "station_id": station_id})
    return rows


def _resolve_action(
    action: dict[str, Any],
    assets: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str, float]:
    area = _text(action.get("secondary_area_id"))
    suffix = _station_suffix(action)
    area_assets = [row for row in assets if _text(row.get("secondary_area_id")) == area]
    exact = [
        row
        for row in area_assets
        if suffix and suffix in {_text(row.get("station_id")), _text(row.get("asset_id"))}
    ]
    if len(exact) == 1:
        return exact[0], "exact_area_station_suffix", 1.0
    action_id = _text(action.get("station_id"))
    canonical = [
        row for row in area_assets
        if action_id and action_id in {_text(row.get("station_id")), _text(row.get("asset_id"))}
    ]
    if len(canonical) == 1:
        return canonical[0], "exact_area_canonical_id", 1.0
    node_id = _text(action.get("node_id"))
    node_matches = [
        row for row in area_assets
        if node_id and node_id in {
            _text(row.get("electrical_node_id")),
            _text(row.get("asset_pcc_synthetic_bus_id")),
            _text(row.get("synthetic_bus_id")),
        }
    ]
    if len(node_matches) == 1:
        return node_matches[0], "exact_area_node", 0.98
    nearby = [
        (row, _distance_m(action, row))
        for row in area_assets
        if _distance_m(action, row) is not None and _distance_m(action, row) <= 50.0
    ]
    if len(nearby) == 1:
        return nearby[0][0], "unique_area_coordinate_50m", 0.9
    if len(exact) > 1 or len(canonical) > 1 or len(node_matches) > 1 or len(nearby) > 1:
        return None, "ambiguous_action_mapping", 0.0
    return None, "unmatched_action_mapping", 0.0


def _station_suffix(action: dict[str, Any]) -> str | None:
    for value in (action.get("demand_point_id"), action.get("station_id")):
        match = re.search(r"public_ev:([^:]+)$", str(value or ""))
        if match:
            return match.group(1)
    return None


def _distance_m(left: dict[str, Any], right: dict[str, Any]) -> float | None:
    lat1, lon1 = _number(left.get("latitude")), _number(left.get("longitude"))
    lat2, lon2 = _number(right.get("latitude")), _number(right.get("longitude"))
    if None in {lat1, lon1, lat2, lon2}:
        return None
    radius = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    value = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return radius * 2 * math.atan2(math.sqrt(value), math.sqrt(1 - value))


def _text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _number(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action-catalog", type=Path, default=DEFAULT_ACTION_CATALOG)
    parser.add_argument("--station-assets-root", type=Path, default=DEFAULT_STATION_ASSETS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    report = build_action_crosswalk(
        action_catalog_path=args.action_catalog,
        station_assets_root=args.station_assets_root,
        output_path=args.output,
        report_path=args.report,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
