from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_export_feeder_rl_dataset_and_ev2gym_adapter(tmp_path) -> None:
    demand_points_path = tmp_path / "demand_points.csv"
    output_dir = tmp_path / "evside_feeder_rl"
    pd.DataFrame(
        [
            {
                "demand_point_id": "dp-1",
                "secondary_area_id": "area-a",
                "node_id": "node-1",
                "demand_type": "public_ev",
                "charger_kw": 22.0,
                "public_ev_capacity_kw": 22.0,
            },
            {
                "demand_point_id": "dp-private",
                "secondary_area_id": "area-a",
                "node_id": "node-private",
                "demand_type": "residential",
                "charger_kw": 7.0,
            },
        ]
    ).to_csv(demand_points_path, index=False)

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "export_feeder_rl_dataset.py"),
            "--demand-points-path",
            str(demand_points_path),
            "--output-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        check=True,
    )
    catalog_path = output_dir / "feeder_ev_action_catalog.csv"
    if not catalog_path.exists():
        catalog_path = output_dir / "feeder_ev_action_catalog.parquet"
    catalog = pd.read_csv(catalog_path) if catalog_path.suffix == ".csv" else pd.read_parquet(catalog_path)

    assert len(catalog) == 1
    assert catalog.iloc[0]["station_id"] == "dt_public_ev:area-a:dp-1"
    assert catalog.iloc[0]["truth_status"] == "feeder_aligned"
    assert "dundee" not in catalog.iloc[0]["station_id"].lower()
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["action_space_source"] == "DigitalTwin public_ev low-voltage feeder nodes"
    assert manifest["export_mode"] == "single_feeder_full"
    assert (output_dir / "quality_report.json").is_file()
    assert (output_dir / "feature_stats.json").is_file()
    quality_report = json.loads((output_dir / "quality_report.json").read_text(encoding="utf-8"))
    assert quality_report["summary"]["missing_node_id_count"] == 0
    assert catalog.iloc[0]["mapping_confidence"] == "exact"

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "export_ev2gym_from_feeder_rl_dataset.py"),
            "--feeder-rl-data-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        check=True,
    )
    topology = json.loads((output_dir / "ev2gym_config" / "charging_topology_ev2gym.json").read_text(encoding="utf-8"))
    manifest = json.loads((output_dir / "ev2gym_config" / "charging_topology_manifest.json").read_text(encoding="utf-8"))
    assert manifest["truth_label"] == "benchmark_not_grid_truth"
    assert len(manifest["charging_stations"]) == len(catalog)
    assert sum(len(transformer["charging_stations"]) for transformer in topology.values()) == len(catalog)

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_ev2gym_feeder_benchmark.py"),
            "--feeder-rl-data-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        check=True,
    )
    report = json.loads((output_dir / "ev2gym_config" / "ev2gym_benchmark_report.json").read_text(encoding="utf-8"))
    assert report["truth_label"] == "ev2gym_benchmark_not_digitaltwin_grid_truth"
    assert report["station_count"] == len(catalog)
