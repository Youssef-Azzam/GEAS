from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def _write_feeder_package(path: Path) -> None:
    path.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "station_id": "dt_public_ev:area-a:dp-1",
                "secondary_area_id": "area-a",
                "demand_point_id": "dp-1",
                "node_id": "node-1",
                "p_base_kw": 0.0,
                "public_ev_capacity_kw": 22.0,
                "charger_kw": 22.0,
                "connector_type": "ac",
                "truth_status": "feeder_aligned",
                "source_system": "digitaltwin_phase39",
            },
            {
                "station_id": "dt_public_ev:area-a:dp-2",
                "secondary_area_id": "area-a",
                "demand_point_id": "dp-2",
                "node_id": "node-2",
                "p_base_kw": 0.0,
                "public_ev_capacity_kw": 50.0,
                "charger_kw": 50.0,
                "connector_type": "rapid",
                "truth_status": "feeder_aligned",
                "source_system": "digitaltwin_phase39",
            },
        ]
    ).to_parquet(path / "feeder_ev_action_catalog.parquet", index=False)


def _write_solver_snapshot(root: Path) -> Path:
    snapshot = root / "snapshot=test_pfopf"
    snapshot.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "scenario_id": "scenario-1",
                "secondary_area_id": "area-a",
                "primary_class": "NEAR",
                "stress_score": 0.62,
                "v_min_pu": 0.956,
                "v_max_pu": 1.02,
                "max_line_loading_percent": 82.0,
                "max_trafo_loading_percent": 76.0,
                "critical_time_index": 3,
            }
        ]
    ).to_parquet(snapshot / "labels.parquet", index=False)
    pd.DataFrame(
        [
            {
                "scenario_id": "scenario-1",
                "secondary_area_id": "area-a",
                "time_index": 3,
                "v_min_pu": 0.956,
                "max_line_loading_percent": 82.0,
                "max_trafo_loading_percent": 76.0,
            }
        ]
    ).to_parquet(snapshot / "per_step_summary.parquet", index=False)
    pd.DataFrame(
        [
            {
                "scenario_id": "scenario-1",
                "secondary_area_id": "area-a",
                "time_index": 3,
                "node_id": "node-1",
                "vm_pu": 0.958,
            }
        ]
    ).to_parquet(snapshot / "pf_node_labels.parquet", index=False)
    return root


def test_pf_opf_indexer_and_candidate_replay_bridge(tmp_path) -> None:
    data_dir = tmp_path / "evside_feeder_rl"
    solver_root = tmp_path / "solver"
    _write_feeder_package(data_dir)
    _write_solver_snapshot(solver_root)

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "index_pf_opf_campaign_artifacts.py"),
            "--output-dir",
            str(data_dir),
            "--search-root",
            str(solver_root),
            "--no-default-roots",
        ],
        cwd=ROOT,
        check=True,
    )
    index = pd.read_parquet(data_dir / "pf_opf_artifact_index.parquet")

    assert len(index) == 1
    assert bool(index.iloc[0]["has_pf_node_labels"]) is True
    assert int(index.iloc[0]["scenario_count"]) == 1

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "export_feeder_candidate_replay_from_pf_opf.py"),
            "--feeder-rl-data-dir",
            str(data_dir),
            "--artifact-index",
            str(data_dir / "pf_opf_artifact_index.parquet"),
            "--target-candidate-rows",
            "4",
            "--fallback-area-reuse",
            "true",
        ],
        cwd=ROOT,
        check=True,
    )
    replay = pd.read_parquet(data_dir / "feeder_grid_advisory_replay.parquet")
    quality = json.loads((data_dir / "candidate_replay_quality_report.json").read_text(encoding="utf-8"))

    assert "node_pf" in set(replay["physical_truth_level"])
    assert "area_pf" in set(replay["physical_truth_level"])
    assert set(replay["model_version"]) == {"digitaltwin_pf_opf_snapshot_v1"}
    assert quality["summary"]["candidate_replay_row_count"] == len(replay)
    assert not replay["station_id"].str.contains("dundee|acn", case=False).any()
