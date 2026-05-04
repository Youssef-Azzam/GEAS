from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from implementation_root.advisory_service.demo_fixtures import DEMO_AREA_ID, DEMO_SNAPSHOT_ID
from implementation_root.advisory_service.snapshot_store import SnapshotNotFoundError, SnapshotStore, _resolve_path


def test_demo_snapshot_loads_with_topology_and_profiles() -> None:
    snapshot = SnapshotStore.demo().load(DEMO_SNAPSHOT_ID, DEMO_AREA_ID)

    assert snapshot.snapshot_id == DEMO_SNAPSHOT_ID
    assert len(snapshot.nodes) >= 3
    assert len(snapshot.edges) >= 2
    assert len(snapshot.base_load_kw_by_step) == 48
    assert len(snapshot.existing_ev_kw_by_step) == 48


def test_unknown_snapshot_fails_clearly() -> None:
    store = SnapshotStore.demo()

    with pytest.raises(SnapshotNotFoundError, match="SNAPSHOT_NOT_FOUND"):
        store.load("missing-snapshot", DEMO_AREA_ID)


def test_missing_windows_path_rebases_without_linux_filename_error(tmp_path: Path) -> None:
    manifest_dir = tmp_path / "repo" / "data" / "manifests"
    manifest_dir.mkdir(parents=True)

    resolved = _resolve_path(
        r"C:\workspace\geas\data\missing\snapshot",
        manifest_dir,
    )

    assert resolved == tmp_path / "repo" / "data" / "missing" / "snapshot"


def test_runtime_snapshot_hides_pf_opf_labels() -> None:
    snapshot = SnapshotStore.demo().load(DEMO_SNAPSHOT_ID, DEMO_AREA_ID)

    runtime_payload = snapshot.runtime_input_payload()

    flattened_keys = set(runtime_payload)
    for node in runtime_payload["nodes"]:
        flattened_keys.update(node)
    for edge in runtime_payload["edges"]:
        flattened_keys.update(edge)
    assert not {"vm_pu", "loading_percent", "served_fraction", "post_control_feasible"} & flattened_keys


def test_explicit_runtime_manifest_loads_snapshot_payload(tmp_path: Path) -> None:
    payload = SnapshotStore.demo().load(DEMO_SNAPSHOT_ID, DEMO_AREA_ID).runtime_input_payload()
    payload["snapshot_id"] = "manifest-snapshot"
    payload["area_id"] = "manifest-area"
    manifest = tmp_path / "runtime_snapshot_manifest.json"
    manifest.write_text(json.dumps({"runtime_snapshots": [payload]}), encoding="utf-8")

    store = SnapshotStore.from_manifest(manifest, include_demo=False)

    loaded = store.load("manifest-snapshot", "manifest-area")
    assert loaded.data_manifest_id == payload["data_manifest_id"]
    assert loaded.summary()["source_kind"] == "runtime_manifest"


def test_runtime_manifest_rejects_leaked_label_columns(tmp_path: Path) -> None:
    payload = SnapshotStore.demo().load(DEMO_SNAPSHOT_ID, DEMO_AREA_ID).runtime_input_payload()
    payload["nodes"][0]["vm_pu"] = 0.99
    manifest = tmp_path / "runtime_snapshot_manifest.json"
    manifest.write_text(json.dumps({"runtime_snapshots": [payload]}), encoding="utf-8")

    with pytest.raises(ValueError, match="LEAKAGE_BLOCKED"):
        SnapshotStore.from_manifest(manifest, include_demo=False)


def test_accepted_training_manifest_discovers_runtime_safe_snapshot(tmp_path: Path) -> None:
    topology_root = tmp_path / "topology"
    scenario_root = tmp_path / "scenario"
    topology_root.mkdir()
    scenario_root.mkdir()
    area_id = "phase3_9_secondary_area:LPN-S000000000001"
    scenario_id = "scenario-001"
    topology_candidate_id = "topology-001"
    pd.DataFrame(
        [
            {
                "electrical_node_id": "source",
                "secondary_area_id": area_id,
                "topology_candidate_id": topology_candidate_id,
                "node_type": "transformer",
                "bus_role": "lv_transformer_bus",
                "p_base_kw": 0.0,
                "q_base_kvar": 0.0,
            },
            {
                "electrical_node_id": "load-1",
                "secondary_area_id": area_id,
                "topology_candidate_id": topology_candidate_id,
                "node_type": "service_terminal",
                "bus_role": "load_bus",
                "p_base_kw": 12.0,
                "q_base_kvar": 3.0,
            },
        ]
    ).to_parquet(topology_root / "electrical_nodes.parquet")
    pd.DataFrame(
        [
            {
                "electrical_edge_id": "edge-1",
                "secondary_area_id": area_id,
                "topology_candidate_id": topology_candidate_id,
                "from_node_id": "source",
                "to_node_id": "load-1",
                "edge_type": "lv_backbone",
                "length_km": 0.05,
                "r_ohm_per_km": 0.268,
                "x_ohm_per_km": 0.082,
                "max_i_ka": 0.2,
            }
        ]
    ).to_parquet(topology_root / "electrical_edges.parquet")
    injections = []
    for step in range(48):
        injections.append(
            {
                "scenario_id": scenario_id,
                "secondary_area_id": area_id,
                "electrical_node_id": "load-1",
                "time_index": step,
                "injection_type": "base_calibrated_load",
                "p_kw": 10.0 + step * 0.1,
                "q_kvar": 2.0,
            }
        )
        injections.append(
            {
                "scenario_id": scenario_id,
                "secondary_area_id": area_id,
                "electrical_node_id": "load-1",
                "time_index": step,
                "injection_type": "existing_ev_load",
                "p_kw": 1.0,
                "q_kvar": 0.0,
            }
        )
    pd.DataFrame(injections).to_parquet(scenario_root / "injection_timeseries.parquet")
    pd.DataFrame(
        [
            {
                "scenario_id": scenario_id,
                "secondary_area_id": area_id,
                "total_ev_peak_kw": 20.0,
                "base_peak_kw": 15.0,
                "pcc_headroom_kw": 80.0,
            }
        ]
    ).to_parquet(scenario_root / "scenarios.parquet")
    sequence_manifest = tmp_path / "balanced_temporal_sequence_manifest.parquet"
    pd.DataFrame(
        [
            {
                "sequence_id": "sequence-001",
                "scenario_id": scenario_id,
                "secondary_area_id": area_id,
                "scenario_root_path": str(scenario_root),
                "topology_root_path": str(topology_root),
                "step_count": 48,
                "expected_steps": 48,
                "sequence_valid_for_training": True,
            }
        ]
    ).to_parquet(sequence_manifest)
    manifest = tmp_path / "latest_balanced_training_dataset.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset_name": "accepted-test-dataset",
                "accepted_for_notebook30": True,
                "accepted_for_notebook36": True,
                "balanced_temporal_sequence_manifest": str(sequence_manifest),
            }
        ),
        encoding="utf-8",
    )

    store = SnapshotStore.from_manifest(manifest, include_demo=False, max_snapshots=1)
    loaded = store.load("sequence-001", area_id)

    assert loaded.data_manifest_id == "accepted-test-dataset"
    assert loaded.base_load_kw_by_step[0] == 10.0
    assert loaded.existing_ev_kw_by_step[0] == 1.0
    assert loaded.thermal_capacity_kw >= 95.0
    assert not loaded.leakage_columns()


def test_training_manifest_translates_repo_local_windows_paths(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    dataset_root = repo_root / "data" / "digital_twin_outputs" / "training_datasets" / "v3"
    topology_root = dataset_root / "topology"
    scenario_root = dataset_root / "scenario"
    topology_root.mkdir(parents=True)
    scenario_root.mkdir(parents=True)
    area_id = "phase3_9_secondary_area:LPN-S000000000002"
    scenario_id = "scenario-002"
    topology_candidate_id = "topology-002"
    pd.DataFrame(
        [
            {
                "electrical_node_id": "source",
                "secondary_area_id": area_id,
                "topology_candidate_id": topology_candidate_id,
                "node_type": "transformer",
                "p_base_kw": 0.0,
                "q_base_kvar": 0.0,
            },
            {
                "electrical_node_id": "load-1",
                "secondary_area_id": area_id,
                "topology_candidate_id": topology_candidate_id,
                "node_type": "load_bus",
                "p_base_kw": 12.0,
                "q_base_kvar": 3.0,
            },
        ]
    ).to_parquet(topology_root / "electrical_nodes.parquet")
    pd.DataFrame(
        [
            {
                "electrical_edge_id": "edge-1",
                "secondary_area_id": area_id,
                "topology_candidate_id": topology_candidate_id,
                "from_node_id": "source",
                "to_node_id": "load-1",
                "edge_type": "lv_backbone",
                "length_km": 0.05,
                "r_ohm_per_km": 0.268,
                "x_ohm_per_km": 0.082,
                "max_i_ka": 0.2,
            }
        ]
    ).to_parquet(topology_root / "electrical_edges.parquet")
    pd.DataFrame(
        [
            {
                "scenario_id": scenario_id,
                "secondary_area_id": area_id,
                "electrical_node_id": "load-1",
                "time_index": step,
                "injection_type": "base_calibrated_load",
                "p_kw": 10.0,
                "q_kvar": 2.0,
            }
            for step in range(48)
        ]
        + [
            {
                "scenario_id": scenario_id,
                "secondary_area_id": area_id,
                "electrical_node_id": "load-1",
                "time_index": step,
                "injection_type": "existing_ev_load",
                "p_kw": 1.0,
                "q_kvar": 0.0,
            }
            for step in range(48)
        ]
    ).to_parquet(scenario_root / "injection_timeseries.parquet")
    sequence_manifest = dataset_root / "balanced_temporal_sequence_manifest.parquet"
    windows_dataset_root = (
        "C:\\workspace\\geas\\data\\digital_twin_outputs\\training_datasets\\v3"
    )
    pd.DataFrame(
        [
            {
                "sequence_id": "sequence-windows-path",
                "scenario_id": scenario_id,
                "secondary_area_id": area_id,
                "scenario_root_path": f"{windows_dataset_root}\\scenario",
                "topology_root_path": f"{windows_dataset_root}\\topology",
                "step_count": 48,
                "expected_steps": 48,
                "sequence_valid_for_training": True,
            }
        ]
    ).to_parquet(sequence_manifest)
    manifest = dataset_root / "latest_balanced_training_dataset.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset_name": "accepted-test-dataset",
                "accepted_for_notebook30": True,
                "accepted_for_notebook36": True,
                "balanced_temporal_sequence_manifest": f"{windows_dataset_root}\\balanced_temporal_sequence_manifest.parquet",
            }
        ),
        encoding="utf-8",
    )

    store = SnapshotStore.from_manifest(manifest, include_demo=False, max_snapshots=1)

    assert store.load("sequence-windows-path", area_id).existing_ev_kw_by_step[0] == 1.0
