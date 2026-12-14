from __future__ import annotations

import json

from src.phase3_9.pandapower_builder import build_pandapower_networks
from tests.test_phase3_9_pandapower_builder import _fixture_bundle


def test_base_powerflow_failure_is_not_phase4_consumable(tmp_path) -> None:
    bundle = _fixture_bundle(tmp_path, v_min_pu=1.01)

    results = build_pandapower_networks(
        bundle["config"],
        bundle["nodes"],
        bundle["edges"],
        bundle["demands"],
        bundle["candidates"],
        snapshot_dir=bundle["snapshot_dir"],
    )

    assert len(results) == 1
    assert bool(results.iloc[0]["converged"])
    assert not bool(results.iloc[0]["qa_pass"])
    assert not bool(results.iloc[0]["phase4_consumable"])
    assert "v_min_below_configured_minimum" in results.iloc[0]["failure_reason"]

    report_path = bundle["snapshot_dir"] / "topology_qa_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["qa_fail_count"] == 1
    assert report["phase4_consumable_count"] == 0
