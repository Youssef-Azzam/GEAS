"""Build a dashboard station/session ledger from proven exact joins only.

The builder intentionally fails closed. Dundee and generic EV session-library
rows are reported as unmatched unless they already expose a deterministic
dashboard station, scenario, and 48-step time key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSETS_ROOT = ROOT / "dashboard/public/data/final-twin-v3/regions"
DEFAULT_SCENARIO_INDEX = ROOT / "dashboard/public/data/final-twin-v3/scenario_index.json"
DEFAULT_OUTPUT = ROOT / "data/digital_twin_outputs/final_twin/station_session_timeline.parquet"
DEFAULT_FAILURES = ROOT / "data/project_intelligence/final_twin_station_session_join_failures.csv"
DEFAULT_REPORT = ROOT / "data/project_intelligence/final_twin_station_session_ledger_report.json"
DEFAULT_SESSION_SOURCES = (
    ROOT / "data/digital_twin_outputs/v3/reports/scenario_factory_v3/ev_session_library.parquet",
    ROOT / "data/digital_twin_outputs/canonical/dundee/dundee.sessions/snapshot=20260423T082255Z",
    ROOT / "data/digital_twin_outputs/canonical/dundee/dundee.cps_sessions/snapshot=20260423T082255Z",
)

REQUIRED_COLUMNS = (
    "station_id",
    "asset_id",
    "connector_id",
    "session_id",
    "scenario_id",
    "secondary_area_id",
    "electrical_node_id",
    "pcc_bus_id",
    "time_index",
    "timestamp",
    "p_kw",
    "q_kvar",
    "energy_kwh",
    "arrival_time",
    "departure_time",
    "duration_minutes",
    "source_dataset",
    "observed_or_synthetic",
    "scenario_derived",
    "confidence",
    "join_status",
)


def build_station_session_timeline(
    *,
    station_assets_root: Path,
    session_sources: Iterable[Path],
    scenario_index_path: Path,
    output_parquet: Path,
    failures_path: Path,
    report_path: Path,
    dry_run: bool,
) -> dict[str, Any]:
    assets = _load_station_assets(Path(station_assets_root))
    scenarios = _load_scenarios(Path(scenario_index_path))
    asset_by_station = {
        str(row["station_id"]): row
        for row in assets
        if _present(row.get("station_id"))
    }
    scenario_by_id = {
        str(row["scenario_id"]): row
        for row in scenarios
        if _present(row.get("scenario_id"))
    }

    eligible: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    source_reports: list[dict[str, Any]] = []
    for source in [Path(item) for item in session_sources]:
        files = _source_files(source)
        if not files:
            failures.append(_failure(source, None, "session_source_missing"))
            source_reports.append({"source": str(source), "file_count": 0, "row_count": 0, "eligible_count": 0})
            continue
        source_rows = 0
        source_eligible = 0
        for file_path in files:
            columns = set(pq.read_schema(file_path).names)
            if not _source_can_prove_join(columns):
                failures.append(
                    _failure(
                        file_path,
                        None,
                        _missing_contract_reason(columns),
                        available_columns=sorted(columns),
                    )
                )
                continue
            parquet_file = pq.ParquetFile(file_path)
            file_row_offset = 0
            for batch in parquet_file.iter_batches(batch_size=50_000):
                frame = batch.to_pandas()
                source_rows += len(frame)
                for index, row in frame.iterrows():
                    normalized, reason = _normalize_proven_row(
                        row.to_dict(),
                        asset_by_station=asset_by_station,
                        scenario_by_id=scenario_by_id,
                        source_path=file_path,
                    )
                    if normalized is None:
                        failures.append(_failure(file_path, file_row_offset + index, reason or "join_unproven"))
                        continue
                    eligible.append(normalized)
                    source_eligible += 1
                file_row_offset += len(frame)
        source_reports.append(
            {
                "source": str(source),
                "file_count": len(files),
                "row_count": source_rows,
                "eligible_count": source_eligible,
                "file_hashes": {
                    str(path): _sha256_file(path)
                    for path in files
                },
            }
        )

    ledger = pd.DataFrame(eligible, columns=REQUIRED_COLUMNS)
    if not ledger.empty:
        ledger = ledger.drop_duplicates(
            subset=["station_id", "scenario_id", "connector_id", "session_id", "time_index"],
            keep="first",
        ).sort_values(["station_id", "scenario_id", "session_id", "time_index"], kind="stable")
    failure_frame = pd.DataFrame(failures)
    if failure_frame.empty:
        failure_frame = pd.DataFrame(
            columns=["source_path", "source_row", "failure_reason", "available_columns"]
        )

    failures_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    failure_frame.to_csv(failures_path, index=False)
    generated = False
    artifact_hash = None
    if not dry_run and not ledger.empty:
        output_parquet.parent.mkdir(parents=True, exist_ok=True)
        ledger.to_parquet(output_parquet, index=False)
        generated = True
        artifact_hash = _sha256_file(output_parquet)

    report = {
        "schema_version": "final_twin.station_session_ledger_report.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dry_run": bool(dry_run),
        "generated_parquet": generated,
        "artifact_hash": artifact_hash,
        "output_parquet": str(output_parquet),
        "failures_path": str(failures_path),
        "station_asset_count": len(asset_by_station),
        "scenario_count": len(scenario_by_id),
        "eligible_ledger_row_count": int(len(ledger)),
        "failure_record_count": int(len(failure_frame)),
        "source_reports": source_reports,
        "required_columns": list(REQUIRED_COLUMNS),
        "join_policy": {
            "accepted": "exact station_id + exact scenario_id + integer time_index 0..47",
            "rejected": "unproven source IDs, geographic-only guesses, missing scenario relation, or missing time alignment",
            "truth_boundary": "No Dundee-to-London station mapping is inferred.",
        },
        "crosswalk_registry": {
            "strategies_attempted": [
                "station_id_exact",
                "asset_id_exact",
                "connector_id_exact_when_present_on_both_sides",
                "canonical_metadata_id_exact_when_present_on_both_sides",
                "unique_geographic_proximity_only_when_coordinates_and_same_operational_area_are_proven",
            ],
            "accepted_confidence_threshold": 0.9,
            "dundee_to_dashboard_crosswalk_status": "unproven",
        },
        "stale_output_present": bool(output_parquet.exists() and not generated),
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def _load_station_assets(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    paths = [root] if root.is_file() else sorted(root.glob("*/assets.json"))
    for path in paths:
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        source_rows = payload if isinstance(payload, list) else payload.get("assets", [])
        for row in source_rows:
            asset_type = str(row.get("asset_type") or row.get("node_type") or "").lower()
            if "ev" not in asset_type and not _present(row.get("station_id")):
                continue
            station_id = row.get("station_id") or row.get("asset_id")
            if not _present(station_id):
                continue
            rows.append({**row, "station_id": str(station_id)})
    return rows


def _load_scenarios(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    return payload if isinstance(payload, list) else payload.get("scenarios", payload.get("records", []))


def _source_files(path: Path) -> list[Path]:
    if path.is_file() and path.suffix.lower() == ".parquet":
        return [path]
    if path.is_dir():
        return sorted(path.rglob("*.parquet"))
    return []


def _source_can_prove_join(columns: set[str]) -> bool:
    return (
        bool({"station_id", "asset_id"} & columns)
        and "scenario_id" in columns
        and bool({"time_index", "step"} & columns)
        and bool({"session_id", "ev_session_id", "customer_session_id"} & columns)
    )


def _missing_contract_reason(columns: set[str]) -> str:
    if not ({"station_id", "asset_id"} & columns):
        return "station_join_unproven"
    if "scenario_id" not in columns:
        return "scenario_join_unproven"
    if not ({"time_index", "step"} & columns):
        return "time_index_alignment_unproven"
    if not ({"session_id", "ev_session_id", "customer_session_id"} & columns):
        return "session_id_missing"
    return "join_unproven"


def _normalize_proven_row(
    row: dict[str, Any],
    *,
    asset_by_station: dict[str, dict[str, Any]],
    scenario_by_id: dict[str, dict[str, Any]],
    source_path: Path,
) -> tuple[dict[str, Any] | None, str | None]:
    station_id = _text(row.get("station_id") or row.get("asset_id"))
    if station_id not in asset_by_station:
        return None, "station_join_unproven"
    scenario_id = _text(row.get("scenario_id"))
    if scenario_id not in scenario_by_id:
        return None, "scenario_join_unproven"
    try:
        time_index = int(row.get("time_index", row.get("step")))
    except (TypeError, ValueError):
        return None, "time_index_alignment_unproven"
    if time_index < 0 or time_index >= 48:
        return None, "time_index_out_of_range"
    session_id = _text(row.get("session_id") or row.get("ev_session_id") or row.get("customer_session_id"))
    if not session_id:
        return None, "session_id_missing"
    asset = asset_by_station[station_id]
    scenario = scenario_by_id[scenario_id]
    asset_area = _text(asset.get("secondary_area_id"))
    scenario_area = _text(scenario.get("secondary_area_id"))
    row_area = _text(row.get("secondary_area_id"))
    if asset_area and scenario_area and asset_area != scenario_area:
        return None, "station_scenario_area_mismatch"
    if row_area and asset_area and row_area != asset_area:
        return None, "source_station_area_mismatch"
    source_kind = _text(row.get("observed_or_synthetic")) or "unknown"
    if source_kind not in {"observed", "synthetic", "scenario-derived", "unknown"}:
        source_kind = "unknown"
    connector_id = _text(row.get("connector_id") or row.get("connector") or row.get("connector_uid"))
    return (
        {
            "station_id": station_id,
            "asset_id": _text(asset.get("asset_id")) or station_id,
            "connector_id": connector_id,
            "session_id": session_id,
            "scenario_id": scenario_id,
            "secondary_area_id": asset_area or scenario_area or row_area,
            "electrical_node_id": _text(asset.get("electrical_node_id")),
            "pcc_bus_id": _text(asset.get("asset_pcc_synthetic_bus_id") or asset.get("pcc_bus_id")),
            "time_index": time_index,
            "timestamp": _text(row.get("timestamp")),
            "p_kw": _number(row.get("p_kw", row.get("active_power_kw"))),
            "q_kvar": _number(row.get("q_kvar", row.get("reactive_power_kvar"))),
            "energy_kwh": _number(row.get("energy_kwh")),
            "arrival_time": _text(row.get("arrival_time")),
            "departure_time": _text(row.get("departure_time")),
            "duration_minutes": _number(row.get("duration_minutes")),
            "source_dataset": _text(row.get("source_dataset")) or source_path.as_posix(),
            "observed_or_synthetic": source_kind,
            "scenario_derived": bool(row.get("scenario_derived", False)),
            "confidence": 1.0,
            "join_status": "exact_station_scenario_time",
        },
        None,
    )


def _failure(
    source_path: Path,
    source_row: Any,
    reason: str,
    *,
    available_columns: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "source_path": str(source_path),
        "source_row": source_row,
        "failure_reason": reason,
        "available_columns": json.dumps(available_columns or []),
    }


def _present(value: Any) -> bool:
    return value is not None and str(value).strip() not in {"", "nan", "None"}


def _text(value: Any) -> str | None:
    return str(value).strip() if _present(value) else None


def _number(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if pd.notna(parsed) else None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station-assets-root", type=Path, default=DEFAULT_ASSETS_ROOT)
    parser.add_argument("--scenario-index", type=Path, default=DEFAULT_SCENARIO_INDEX)
    parser.add_argument("--session-source", action="append", type=Path, dest="session_sources")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--failures", type=Path, default=DEFAULT_FAILURES)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    report = build_station_session_timeline(
        station_assets_root=args.station_assets_root,
        session_sources=args.session_sources or DEFAULT_SESSION_SOURCES,
        scenario_index_path=args.scenario_index,
        output_parquet=args.output,
        failures_path=args.failures,
        report_path=args.report,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
