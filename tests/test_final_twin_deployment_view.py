from __future__ import annotations

import json
from pathlib import Path

from scripts.build_final_twin_deployment_view import build_deployment_view


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_deployment_view_removes_zero_ev_and_embeds_filter_metadata(tmp_path: Path) -> None:
    source = tmp_path / "source"
    output = Path(__file__).parents[1] / "deploy/runtime/test-final-twin-view"
    report = tmp_path / "report.json"
    policy = tmp_path / "policy.json"
    ev_region = "region-ev"
    zero_region = "region-zero"
    scenario_id = "scenario-ev"

    _write(source / "manifest.json", {"schema_version": "source"})
    _write(source / "summary.json", {"region_count": 2, "scenario_count": 2})
    _write(source / "region_index.json", [
        {"region_key": ev_region, "area_numeric_id": 1, "public_station_count": 2, "node_count": 3, "cable_count": 2, "asset_count": 2},
        {"region_key": zero_region, "area_numeric_id": 2, "public_station_count": 0, "node_count": 3, "cable_count": 2, "asset_count": 0},
    ])
    _write(source / "scenario_index.json", [])
    for region, local_scenario in [(ev_region, scenario_id), (zero_region, "scenario-zero")]:
        region_root = source / "regions" / region
        for name in ("assets.json", "cables.json", "edges.json", "gnn.json", "loads.json", "nodes.json", "transformers.json", "validation.json"):
            _write(region_root / name, [])
        _write(region_root / "scenarios.json", [{"scenario_id": local_scenario, "region_key": region, "primary_class": "SAFE"}])
    _write(policy, {"records": [
        {
            "scenario_id": scenario_id,
            "safe_scenario_id": scenario_id,
            "region_key": ev_region,
            "ev_station_count": 2,
            "coverage_status": "support_backed",
            "dashboard_primary": True,
            "live_advisory_ready": True,
            "opf_bridge_candidate": False,
            "primary_class": "SAFE",
        },
        {
            "scenario_id": "scenario-zero",
            "safe_scenario_id": "scenario-zero",
            "region_key": zero_region,
            "ev_station_count": 0,
            "coverage_status": "support_backed",
            "dashboard_primary": True,
            "live_advisory_ready": True,
            "opf_bridge_candidate": False,
            "primary_class": "SAFE",
        },
    ]})

    try:
        result = build_deployment_view(
            source_root=source,
            policy_path=policy,
            output_root=output,
            report_path=report,
            mode="live-advisory-ready",
        )
        regions = json.loads((output / "region_index.json").read_text(encoding="utf-8"))
        scenarios = json.loads((output / "scenario_index.json").read_text(encoding="utf-8"))

        assert result["deployment_region_count"] == 1
        assert [row["region_key"] for row in regions] == [ev_region]
        assert scenarios[0]["live_advisory_ready"] is True
        assert scenarios[0]["ev_station_count"] == 2
        assert not (output / "regions" / zero_region).exists()
    finally:
        if output.exists():
            import shutil

            shutil.rmtree(output)
