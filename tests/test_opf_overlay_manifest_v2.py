from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.build_opf_overlay_manifest import build_manifest


def _write_dataset(root: Path, name: str, frame: pd.DataFrame) -> None:
    target = root / name
    target.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(target / "part_00000.parquet", index=False)


def _bridge(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "pf_scenario_id": "pf-scenario",
                        "region_key": "area-a",
                        "secondary_area_id": "area:a",
                        "scenario_family": "boundary_safe",
                        "opf_scenario_id": "opf-scenario",
                        "opf_dashboard_usable": True,
                        "bridge_status": "unique_usable",
                        "match_method": "area_base_family",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def _aggregate(root: Path, *, conflicting_schedule: bool = False) -> None:
    schedule_rows = [
        {
            "scenario_id": "opf-scenario",
            "solver_status_detail": "solved",
            "valid_for_regression": True,
            "all48_complete": True,
            "timesteps_solved": 48,
            "timesteps_post_pf_converged": 48,
            "post_control_primary_class_canonical": "SAFE",
            "post_control_v_min_pu": 0.98,
            "post_control_v_max_pu": 1.03,
            "post_control_max_line_loading_percent": 70.0,
            "post_control_max_trafo_loading_percent": 72.0,
            "total_original_ev_kwh": 240.0,
            "total_optimized_ev_kwh": 240.0,
            "total_served_ev_kwh": 240.0,
            "total_unserved_ev_kwh": 0.0,
            "energy_conservation_error_kwh": 0.0,
            "runtime_seconds": 4.2,
            "solver_name": "CLARABEL",
            "opf_relaxation_exactness_status": "tight",
        }
    ]
    if conflicting_schedule:
        schedule_rows.append({**schedule_rows[0], "post_control_v_min_pu": 0.91})
    _write_dataset(root, "opf_ac_schedule_labels.parquet", pd.DataFrame(schedule_rows))
    _write_dataset(
        root,
        "opf_ac_solver_status.parquet",
        pd.DataFrame(
            [
                {
                    "scenario_id": "opf-scenario",
                    "runtime_seconds": 4.2,
                    "solver_name": "CLARABEL",
                    "solver_termination_status": "optimal",
                }
            ]
        ),
    )
    _write_dataset(
        root,
        "opf_ac_terminal_labels.parquet",
        pd.DataFrame(
            [
                {
                    "scenario_id": "opf-scenario",
                    "controllable_terminal_id": "terminal-a",
                    "time_index": step,
                    "original_ev_p_kw": 10.0,
                    "optimized_ev_p_kw": 10.0,
                    "optimized_ev_q_kvar": 2.0,
                    "ev_cap_kw": 20.0,
                    "served_energy_kwh": 5.0,
                    "unserved_energy_kwh": 0.0,
                    "post_control_pf_converged": True,
                }
                for step in range(48)
            ]
        ),
    )
    _write_dataset(
        root,
        "opf_ac_constraint_labels.parquet",
        pd.DataFrame(
            [
                {
                    "scenario_id": "opf-scenario",
                    "time_index": step,
                    "post_control_pf_converged": True,
                    "post_control_v_min_pu": 0.98,
                    "post_control_v_max_pu": 1.03,
                    "post_control_max_line_loading_percent": 70.0,
                    "post_control_max_trafo_loading_percent": 72.0,
                    "voltage_constraints_satisfied": True,
                    "thermal_constraints_satisfied": True,
                }
                for step in range(48)
            ]
        ),
    )


def test_manifest_v2_publishes_hashed_schedule_and_constraint_overlay(tmp_path: Path) -> None:
    bridge = tmp_path / "bridge.json"
    aggregate = tmp_path / "aggregate"
    output = tmp_path / "manifest.json"
    artifact_root = tmp_path / "overlays"
    validation_output = tmp_path / "fallback-validation.json"
    _bridge(bridge)
    _aggregate(aggregate)

    manifest = build_manifest(
        bridge_path=bridge,
        aggregate_root=aggregate,
        output_path=output,
        artifact_root=artifact_root,
        validation_output=validation_output,
    )

    assert manifest["schema_version"] == "final_twin.opf_overlay_manifest.v2"
    assert manifest["summary"]["overlay_safe_count"] == 1
    record = manifest["records"][0]
    assert record["safe_for_dashboard_overlay"] is True
    assert record["capabilities"] == {
        "scenario_summary": True,
        "terminal_schedule": True,
        "constraint_timeline": True,
        "node_overlay": False,
        "edge_overlay": False,
    }
    assert record["artifact_hash"].startswith("sha256:")
    artifact = output.parent / record["artifact_uri"]
    assert artifact.exists()
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert len(payload["schedule_timeline"]) == 48
    assert len(payload["constraint_timeline"]) == 48
    assert payload["network_overlay_available"] is False
    validation = json.loads(validation_output.read_text(encoding="utf-8"))
    assert validation["source_manifest"] == str(output)
    assert validation["source_manifest_hash"] == manifest["manifest_hash"]
    assert validation["passed"] is True


def test_manifest_v2_rejects_conflicting_duplicate_solver_rows(tmp_path: Path) -> None:
    bridge = tmp_path / "bridge.json"
    aggregate = tmp_path / "aggregate"
    _bridge(bridge)
    _aggregate(aggregate, conflicting_schedule=True)

    manifest = build_manifest(
        bridge_path=bridge,
        aggregate_root=aggregate,
        output_path=tmp_path / "manifest.json",
        artifact_root=tmp_path / "overlays",
    )

    assert manifest["summary"]["overlay_safe_count"] == 0
    assert manifest["records"][0]["safe_for_dashboard_overlay"] is False
    assert "conflicting_duplicate_schedule_rows" in manifest["records"][0]["validation_errors"]
