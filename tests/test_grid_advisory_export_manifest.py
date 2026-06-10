from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_export_evside_grid_advisory_replay_writes_manifest(tmp_path) -> None:
    evside_root = tmp_path / "evside"
    processed = evside_root / "data" / "processed"
    processed.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "station_id": "station-a",
                "station_name": "Station A",
                "cp_count_total": 2,
                "connector_mix_total": "ac",
            }
        ]
    ).to_csv(processed / "station_master.csv", index=False)
    pd.DataFrame(
        [
            {
                "station_id": "station-a",
                "transformer_id": "tx-a",
                "transformer_name": "TX A",
            }
        ]
    ).to_csv(processed / "transformer_station_map.csv", index=False)
    pd.DataFrame(
        [
            {
                "station_id": "station-a",
                "zone_id": "zone-a",
                "zone_name": "Zone A",
            }
        ]
    ).to_csv(processed / "station_zone_map.csv", index=False)

    output_dir = tmp_path / "grid_advisory_replay"
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "export_evside_grid_advisory_replay.py"),
            "--evside-root",
            str(evside_root),
            "--output-dir",
            str(output_dir),
            "--max-rows",
            "2",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    manifest = json.loads((output_dir / "advisory_dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["row_counts"]["station_area_mapping"] == 1
    assert manifest["row_counts"]["rl_candidate_advisory"] == 2
    assert (output_dir / "model_card.json").is_file()
