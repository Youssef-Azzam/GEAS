from __future__ import annotations

import json
from pathlib import Path

from src.phase3_9.config import DatasetInput, Phase39Config
from src.phase3_9.run_phase3_9 import run_phase3_9_london_rnm_lite
from src.phase3_9.schemas import SNAPSHOT_OUTPUT_CONTRACT


def test_phase3_9_config_loads() -> None:
    from src.phase3_9.config import load_phase39_config

    config = load_phase39_config()
    assert config.snapshot_root.name == "phase3_9"
    assert "metadata.json" in config.expected_outputs


def test_phase3_9_snapshot_path_is_created(tmp_path: Path) -> None:
    required_input = tmp_path / "input.parquet"
    required_input.write_text("placeholder", encoding="utf-8")
    catalogue = tmp_path / "catalogue.yaml"
    catalogue.write_text("items: []", encoding="utf-8")

    config = Phase39Config(
        project_root=tmp_path,
        config_path=tmp_path / "phase3_9.yaml",
        name="test phase 3.9",
        region_name="London",
        topology_source="phase3_9_ukpn_anchored_london_rnm_lite",
        implementation_root=tmp_path / "implementation_root",
        snapshot_root=tmp_path / "implementation_root" / "topology" / "phase3_9",
        latest_snapshot_path=tmp_path
        / "implementation_root"
        / "topology"
        / "phase3_9"
        / "latest_snapshot.json",
        required_inputs={
            "required_input": DatasetInput(
                key="required_input",
                path=required_input,
                description="required test input",
            )
        },
        optional_inputs={},
        equipment_catalogues={
            "catalogue": DatasetInput(
                key="catalogue",
                path=catalogue,
                description="test catalogue",
            )
        },
        expected_outputs=list(SNAPSHOT_OUTPUT_CONTRACT),
    )

    result = run_phase3_9_london_rnm_lite(config, snapshot_id="test-snapshot", metadata_only=True)

    assert result["status"] == "snapshot_created"
    snapshot_dir = Path(result["snapshot"]["snapshot_dir"])
    metadata_path = snapshot_dir / "metadata.json"
    latest_path = config.latest_snapshot_path
    assert snapshot_dir.exists()
    assert (snapshot_dir / "pandapower_nets").exists()
    assert metadata_path.exists()
    assert latest_path.exists()

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    assert metadata["expected_outputs"] == list(SNAPSHOT_OUTPUT_CONTRACT)
    assert latest["phase39_snapshot_id"] == "test-snapshot"
