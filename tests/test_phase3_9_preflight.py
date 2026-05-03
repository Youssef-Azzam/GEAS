from __future__ import annotations

from src.phase3_9.config import load_phase39_config
from src.phase3_9.preflight import run_preflight


def test_phase3_9_imports_and_preflight_runs() -> None:
    config = load_phase39_config()
    result = run_preflight(config)

    assert config.topology_source == "phase3_9_ukpn_anchored_london_rnm_lite"
    assert result.gate in {"PASS", "PASS_WITH_CAVEATS"}
    assert result.passed
    assert "os_open_roads_london" in config.required_inputs
