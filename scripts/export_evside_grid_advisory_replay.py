"""Export a local EV-side grid advisory replay from Dundee station artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import pandas as pd

from grid_advisory.contracts import ConstraintEnvelopeRequest, GridSchedulePoint, GridScheduleProposal
from grid_advisory.service import GridAdvisoryService


DEFAULT_EVSIDE_ROOT = (
    REPO_ROOT
    / "EV-side"
    / "ev-smart-charging-MARL"
    / "ev-smart-charging-MARL"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evside-root", type=Path, default=DEFAULT_EVSIDE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "grid_advisory_replay")
    parser.add_argument("--max-rows", type=int, default=1000)
    parser.add_argument("--timebase-minutes", type=int, default=30)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    evside_root = args.evside_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    processed_dir = evside_root / "data" / "processed"
    stations = pd.read_csv(processed_dir / "station_master.csv")
    transformer_map = pd.read_csv(processed_dir / "transformer_station_map.csv")
    zone_map = pd.read_csv(processed_dir / "station_zone_map.csv")
    station_mapping = _build_station_mapping(stations, transformer_map, zone_map)
    advisory = _build_candidate_advisory(
        station_mapping=station_mapping,
        max_rows=max(int(args.max_rows), 1),
        timebase_minutes=max(int(args.timebase_minutes), 1),
    )
    envelopes = _build_constraint_envelopes(station_mapping, timebase_minutes=max(int(args.timebase_minutes), 1))
    catalog = pd.DataFrame(
        [
            {
                "episode_id": "local_replay_demo",
                "split": "integration",
                "source": "evside_dundee_station_mapping",
                "candidate_rows": len(advisory),
            }
        ]
    )
    model_card = {
        "model_version": "mock_local_v1",
        "source": "DigitalTwin deterministic local advisory export",
        "evside_root": str(evside_root),
        "mapping_status": "demo_integration_mapping",
        "limitations": [
            "Generated rows are deterministic integration data.",
            "Replace station-area mappings with validated Dundee-to-grid topology before thesis-grade grid conclusions.",
        ],
    }

    written = {
        "station_area_mapping": _write_frame(station_mapping, output_dir / "station_area_mapping.parquet"),
        "rl_candidate_advisory": _write_frame(advisory, output_dir / "rl_candidate_advisory.parquet"),
        "constraint_envelopes": _write_frame(envelopes, output_dir / "constraint_envelopes.parquet"),
        "rl_episode_catalog": _write_frame(catalog, output_dir / "rl_episode_catalog.parquet"),
    }
    (output_dir / "model_card.json").write_text(json.dumps(model_card, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "export_version": "grid_advisory_replay_v1",
        "model_version": "mock_local_v1",
        "evside_root": str(evside_root),
        "output_dir": str(output_dir),
        "files": {**written, "model_card": str(output_dir / "model_card.json")},
        "row_counts": {
            "station_area_mapping": len(station_mapping),
            "rl_candidate_advisory": len(advisory),
            "constraint_envelopes": len(envelopes),
            "rl_episode_catalog": len(catalog),
        },
    }
    (output_dir / "advisory_dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))
    return 0


def _build_station_mapping(stations: pd.DataFrame, transformer_map: pd.DataFrame, zone_map: pd.DataFrame) -> pd.DataFrame:
    frame = stations.merge(transformer_map, on="station_id", how="left", suffixes=("", "_transformer"))
    frame = frame.merge(zone_map[["station_id", "zone_id", "zone_name"]], on="station_id", how="left")
    frame["station_name"] = _coalesce_columns(frame, ["station_name", "station_name_transformer", "station_name_x", "station_name_y"])
    frame["zone_id"] = _coalesce_columns(frame, ["zone_id", "zone_id_transformer", "zone_id_x", "zone_id_y"])
    frame["zone_name"] = _coalesce_columns(frame, ["zone_name", "zone_name_x", "zone_name_y"])
    frame["area_id"] = frame["transformer_id"].fillna(frame["zone_id"]).fillna(frame["station_id"])
    frame["mapping_version"] = "dundee_demo_integration_mapping_v1"
    columns = [
        "station_id",
        "station_name",
        "zone_id",
        "zone_name",
        "transformer_id",
        "transformer_name",
        "area_id",
        "mapping_version",
    ]
    available = [column for column in columns if column in frame.columns]
    return frame[available].drop_duplicates("station_id").sort_values("station_id").reset_index(drop=True)


def _coalesce_columns(frame: pd.DataFrame, names: list[str]) -> pd.Series:
    values = pd.Series([None] * len(frame), index=frame.index, dtype=object)
    for name in names:
        if name in frame.columns:
            values = values.where(values.notna(), frame[name])
    return values


def _build_candidate_advisory(
    *,
    station_mapping: pd.DataFrame,
    max_rows: int,
    timebase_minutes: int,
) -> pd.DataFrame:
    service = GridAdvisoryService()
    timestamps = pd.date_range("2024-01-01 00:00:00", periods=48, freq=f"{timebase_minutes}min")
    rows: list[dict] = []
    for station_row in station_mapping.to_dict(orient="records"):
        for timestamp in timestamps:
            proposal = GridScheduleProposal(
                request_id=f"local_replay_{len(rows) + 1:06d}",
                episode_id="local_replay_demo",
                station_id=str(station_row["station_id"]),
                area_id=str(station_row["area_id"]),
                start_timestamp=timestamp.to_pydatetime(),
                timebase_minutes=timebase_minutes,
                duration_steps=2,
                requested_energy_kwh=24.0,
                charger_kw=22.0,
                ev_schedule=[
                    GridSchedulePoint(time_index=0, p_kw=22.0, q_kvar=0.0),
                    GridSchedulePoint(time_index=1, p_kw=22.0, q_kvar=0.0),
                ],
            )
            response = service.evaluate(proposal)
            rows.append(
                {
                    "request_id": proposal.request_id,
                    "episode_id": proposal.episode_id,
                    "station_id": proposal.station_id,
                    "area_id": proposal.area_id,
                    "start_timestamp": proposal.start_timestamp.isoformat(),
                    **response.model_dump(mode="json"),
                    "reason_codes": json.dumps(response.reason_codes),
                }
            )
            if len(rows) >= max_rows:
                return pd.DataFrame(rows)
    return pd.DataFrame(rows)


def _build_constraint_envelopes(station_mapping: pd.DataFrame, *, timebase_minutes: int) -> pd.DataFrame:
    service = GridAdvisoryService()
    rows = []
    for station_row in station_mapping.to_dict(orient="records"):
        payload = ConstraintEnvelopeRequest(
            area_id=str(station_row["area_id"]),
            station_id=str(station_row["station_id"]),
            timebase_minutes=timebase_minutes,
            horizon_steps=2,
        )
        envelope = service.envelope(payload)
        rows.append(
            {
                "area_id": payload.area_id,
                "station_id": payload.station_id,
                "timebase_minutes": envelope.timebase_minutes,
                "max_allowed_kw": envelope.max_allowed_kw,
                "model_version": envelope.model_version,
                "reason_codes": json.dumps(envelope.reason_codes),
            }
        )
    return pd.DataFrame(rows)


def _write_frame(frame: pd.DataFrame, parquet_path: Path) -> str:
    try:
        frame.to_parquet(parquet_path, index=False)
        return str(parquet_path)
    except Exception:
        csv_path = parquet_path.with_suffix(".csv")
        frame.to_csv(csv_path, index=False)
        return str(csv_path)


if __name__ == "__main__":
    raise SystemExit(main())
