from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.phase4.scenario_solver import (
    PHASE38_TOPOLOGY_SOURCE,
    PHASE39_TOPOLOGY_SOURCE,
    BuiltNetwork,
    _build_injections,
    _build_phase39_scenario_manifest,
    _build_time_grid,
    _enforce_topology_source_gate,
    _extract_line_step_results,
    _line_loading_exports_are_consistent,
    _phase39_topology_metadata_from_summary,
    _scenario_row,
)
from src.phase4.public_ev_profile_sampler import sample_profiles_for_scenario, validate_profiles


def test_base_no_ev_and_depot_only_semantics_are_forced() -> None:
    base = _scenario_row(
        scenario_batch_id="batch",
        bridge_snapshot_id="bridge",
        topology_snapshot_id="topology",
        topology_source=PHASE39_TOPOLOGY_SOURCE,
        topology_truth_status="representative",
        route_truth_status="not_cable_truth",
        topology_consumed=True,
        graph_snapshot_id="graph",
        canonical_snapshot_id="canonical",
        family="base_no_ev",
        scenario_index=1,
        region_id="area-1",
        simbench_network_id="candidate-1",
        target_depot_id="",
        target_depot_name="",
        target_asset_node_id="",
        target_simbench_node_id="",
        bridge_confidence=0.8,
        review_required=False,
        placement_truth_status="",
        materialized_node_id="",
        synthetic_bus_id="",
        horizon_steps=2,
        time_resolution_minutes=15,
        overrides={"public_ev_multiplier": 9.0, "depot_ev_multiplier": 9.0},
        topology_candidate_id="candidate-1",
        candidate_type="average_brownfield",
        secondary_area_id="area-1",
    )
    depot = _scenario_row(
        scenario_batch_id="batch",
        bridge_snapshot_id="bridge",
        topology_snapshot_id="topology",
        topology_source=PHASE39_TOPOLOGY_SOURCE,
        topology_truth_status="representative",
        route_truth_status="not_cable_truth",
        topology_consumed=True,
        graph_snapshot_id="graph",
        canonical_snapshot_id="canonical",
        family="depot_unmanaged",
        scenario_index=2,
        region_id="area-1",
        simbench_network_id="candidate-1",
        target_depot_id="",
        target_depot_name="",
        target_asset_node_id="",
        target_simbench_node_id="",
        bridge_confidence=0.8,
        review_required=False,
        placement_truth_status="",
        materialized_node_id="",
        synthetic_bus_id="",
        horizon_steps=2,
        time_resolution_minutes=15,
        overrides={"public_ev_multiplier": 3.0},
        topology_candidate_id="candidate-1",
        candidate_type="average_brownfield",
        secondary_area_id="area-1",
    )

    assert base["public_ev_multiplier"] == 0.0
    assert base["depot_ev_multiplier"] == 0.0
    assert depot["public_ev_multiplier"] == 0.0
    assert base["topology_candidate_id"] == "candidate-1"


def test_phase39_injections_use_time_grid_step_hours_and_base_no_ev_has_no_ev_rows() -> None:
    time_grid = _build_time_grid(
        scenario_batch_id="batch",
        start_utc="2026-01-15T00:00:00Z",
        horizon_steps=2,
        time_resolution_minutes=15,
    )
    manifest = pd.DataFrame(
        [
            _scenario_row(
                scenario_batch_id="batch",
                bridge_snapshot_id="bridge",
                topology_snapshot_id="topology",
                topology_source=PHASE39_TOPOLOGY_SOURCE,
                topology_truth_status="representative",
                route_truth_status="not_cable_truth",
                topology_consumed=True,
                graph_snapshot_id="graph",
                canonical_snapshot_id="canonical",
                family="base_no_ev",
                scenario_index=1,
                region_id="area-1",
                simbench_network_id="candidate-1",
                target_depot_id="",
                target_depot_name="",
                target_asset_node_id="",
                target_simbench_node_id="",
                bridge_confidence=0.8,
                review_required=False,
                placement_truth_status="",
                materialized_node_id="",
                synthetic_bus_id="",
                horizon_steps=2,
                time_resolution_minutes=15,
                topology_candidate_id="candidate-1",
                candidate_type="average_brownfield",
                secondary_area_id="area-1",
            )
        ]
    )
    bridge_frames = {
        "phase3_9_demand_points": pd.DataFrame(
            [
                {
                    "demand_point_id": "dp-public",
                    "secondary_area_id": "area-1",
                    "demand_type": "public_ev",
                    "source_asset_id": "station-1",
                    "p_base_kw": 20.0,
                    "q_base_kvar": 5.0,
                    "p_ev_capacity_kw": 50.0,
                    "q_ev_capacity_kvar": 10.0,
                    "confidence": 0.7,
                    "truth_status": "real_asset_inferred_attachment",
                }
            ]
        )
    }
    baseline = pd.DataFrame({"step": [0, 1], "baseline_multiplier_shape": [1.0, 1.0]})
    depot_shapes = pd.DataFrame({"depot_name": ["__fallback__", "__fallback__"], "step": [0, 1]})
    public = pd.DataFrame({"step": [0, 1], "public_ev_shape": [1.0, 1.0]})

    injections, nodal = _build_injections(
        scenario_manifest=manifest,
        bridge_frames=bridge_frames,
        time_grid=time_grid,
        baseline_profile_shape=baseline,
        depot_profile_shapes=depot_shapes,
        public_profile_shape=public,
    )

    assert set(injections["step_hours"]) == {0.25}
    assert set(injections["native_time_resolution_minutes"]) == {15}
    assert set(injections["solver_time_resolution_minutes"]) == {15}
    assert set(injections["resampling_method"]) == {"none_native_configured_grid"}
    assert {"native_time_resolution_minutes", "solver_time_resolution_minutes", "resampling_method", "step_hours"}.issubset(nodal.columns)
    assert injections["depot_background_energy_kwh"].iloc[0] == pytest.approx(0.0)
    assert injections["public_ev_energy_kwh"].iloc[0] == pytest.approx(0.0)
    assert nodal.empty


def test_time_grid_contract_supports_15_and_30_minute_energy() -> None:
    grid_15 = _build_time_grid(
        scenario_batch_id="batch",
        start_utc="2026-01-15T00:00:00Z",
        horizon_steps=4,
        time_resolution_minutes=15,
    )
    grid_30 = _build_time_grid(
        scenario_batch_id="batch",
        start_utc="2026-01-15T00:00:00Z",
        horizon_steps=4,
        time_resolution_minutes=30,
    )

    assert set(grid_15["step_hours"]) == {0.25}
    assert set(grid_30["step_hours"]) == {0.5}
    assert (grid_15["step_hours"] * 10.0).sum() == pytest.approx(10.0)
    assert (grid_30["step_hours"] * 10.0).sum() == pytest.approx(20.0)
    for grid, minutes in [(grid_15, 15), (grid_30, 30)]:
        assert set(grid["native_time_resolution_minutes"]) == {minutes}
        assert set(grid["solver_time_resolution_minutes"]) == {minutes}
        assert set(grid["resampling_method"]) == {"none_native_configured_grid"}


def test_phase39_public_ev_station_profiles_are_varied_reproducible_and_capped() -> None:
    time_grid = _build_time_grid(
        scenario_batch_id="batch",
        start_utc="2026-01-15T00:00:00Z",
        horizon_steps=12,
        time_resolution_minutes=30,
    )
    scenario = _scenario_row(
        scenario_batch_id="batch",
        bridge_snapshot_id="bridge",
        topology_snapshot_id="topology",
        topology_source=PHASE39_TOPOLOGY_SOURCE,
        topology_truth_status="representative",
        route_truth_status="not_cable_truth",
        topology_consumed=True,
        graph_snapshot_id="graph",
        canonical_snapshot_id="canonical",
        family="public_ev_pressure_high",
        scenario_index=1,
        region_id="area-1",
        simbench_network_id="candidate-1",
        target_depot_id="",
        target_depot_name="",
        target_asset_node_id="",
        target_simbench_node_id="",
        bridge_confidence=0.8,
        review_required=False,
        placement_truth_status="",
        materialized_node_id="",
        synthetic_bus_id="",
        horizon_steps=12,
        time_resolution_minutes=30,
        topology_candidate_id="candidate-1",
        candidate_type="average_brownfield",
        secondary_area_id="area-1",
    )
    demands = pd.DataFrame(
        [
            {
                "demand_point_id": f"dp-public-{idx}",
                "secondary_area_id": "area-1",
                "demand_type": "public_ev",
                "source_asset_id": f"station-{idx}",
                "p_base_kw": 0.0,
                "q_base_kvar": 0.0,
                "p_ev_capacity_kw": capacity,
                "q_ev_capacity_kvar": capacity * 0.2,
                "confidence": 0.7,
                "truth_status": "real_asset_inferred_attachment",
            }
            for idx, capacity in enumerate([7.4, 11.0, 22.0, 50.0, 75.0, 120.0], start=1)
        ]
    )
    bridge_frames = {"phase3_9_demand_points": demands}
    baseline = pd.DataFrame({"step": range(12), "baseline_multiplier_shape": [1.0] * 12})
    depot_shapes = pd.DataFrame(
        {
            "depot_name": ["__fallback__"] * 12,
            "step": range(12),
            "background_shape": [0.0] * 12,
            "historical_shape": [0.0] * 12,
            "unmanaged_shape": [0.0] * 12,
            "smart_shape": [0.0] * 12,
            "profiled_shape": [0.0] * 12,
        }
    )
    public = pd.DataFrame(
        {
            "step": range(12),
            "public_ev_shape": [0.15, 0.2, 0.35, 0.55, 0.7, 0.9, 1.0, 0.8, 0.6, 0.42, 0.25, 0.18],
        }
    )

    manifest = pd.DataFrame([scenario])
    injections, nodal = _build_injections(
        scenario_manifest=manifest,
        bridge_frames=bridge_frames,
        time_grid=time_grid,
        baseline_profile_shape=baseline,
        depot_profile_shapes=depot_shapes,
        public_profile_shape=public,
    )
    injections_2, nodal_2 = _build_injections(
        scenario_manifest=manifest,
        bridge_frames=bridge_frames,
        time_grid=time_grid,
        baseline_profile_shape=baseline,
        depot_profile_shapes=depot_shapes,
        public_profile_shape=public,
    )

    public_rows = nodal[nodal["component"].eq("public_ev_ambient")].copy()
    assert not public_rows.empty
    pivot = public_rows.pivot_table(
        index="demand_point_id",
        columns="step",
        values="active_power_kw",
        aggfunc="sum",
        fill_value=0.0,
    )
    normalized = pivot.div(pivot.max(axis=1).replace(0.0, pd.NA), axis=0).fillna(0.0).round(3)
    assert len(normalized.drop_duplicates()) > 1
    assert normalized.iloc[0].corr(normalized.iloc[1]) < 0.999
    assert public_rows["active_power_kw"].ge(0.0).all()
    assert (public_rows["active_power_kw"] <= public_rows["station_capacity_kw"].astype(float) + 1e-9).all()
    assert injections["public_ev_kw"].max() <= demands["p_ev_capacity_kw"].sum() + 1e-9
    assert injections["public_ev_kw"].sum() > 0.0

    compare_columns = [
        "scenario_id",
        "step",
        "demand_point_id",
        "active_power_kw",
        "station_profile_id",
        "profile_seed",
        "local_multiplier",
        "arrival_shift_steps",
        "utilization_factor",
        "active_probability",
        "public_ev_profile_class",
    ]
    left = nodal[compare_columns].sort_values(compare_columns[:3]).reset_index(drop=True)
    right = nodal_2[compare_columns].sort_values(compare_columns[:3]).reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)
    pd.testing.assert_frame_equal(injections[["scenario_id", "step", "public_ev_kw"]], injections_2[["scenario_id", "step", "public_ev_kw"]])


def test_public_ev_profile_sampler_pressure_ordering_and_caps() -> None:
    stations = pd.DataFrame(
        {
            "station_id": [f"station-{idx}" for idx in range(8)],
            "charger_capacity_kw": [7.4, 11.0, 22.0, 50.0, 75.0, 120.0, 43.0, 150.0],
            "connector_count": [1] * 8,
        }
    )
    low = sample_profiles_for_scenario(stations, "scenario-low", pressure_level="low")
    medium = sample_profiles_for_scenario(stations, "scenario-medium", pressure_level="medium")
    high = sample_profiles_for_scenario(stations, "scenario-high", pressure_level="high")

    assert validate_profiles(high)["pass"]
    assert sum(p["total_energy_kwh"] for p in low) < sum(p["total_energy_kwh"] for p in medium)
    assert sum(p["total_energy_kwh"] for p in medium) < sum(p["total_energy_kwh"] for p in high)
    repeat = sample_profiles_for_scenario(stations, "scenario-high", pressure_level="high")
    assert [p["profile_kw"] for p in high] == [p["profile_kw"] for p in repeat]


def test_phase38_serious_solver_gate_blocks_without_diagnostic_flag(tmp_path: Path) -> None:
    meta = {
        "topology_source": PHASE38_TOPOLOGY_SOURCE,
        "topology_root": str(tmp_path / "missing_phase38"),
    }

    with pytest.raises(RuntimeError, match="deprecated"):
        _enforce_topology_source_gate(
            meta,
            requested_source="phase3_8",
            run_solver=True,
            allow_deprecated_phase3_8_diagnostic=False,
        )

    _enforce_topology_source_gate(
        meta,
        requested_source="phase3_8",
        run_solver=True,
        allow_deprecated_phase3_8_diagnostic=True,
    )
    assert meta["diagnostic_only"] is True


def test_phase39_metadata_filters_to_qa_passing_candidates(tmp_path: Path) -> None:
    root = tmp_path / "snapshot=phase39"
    root.mkdir()
    pd.DataFrame(
        [
            {"topology_candidate_id": "candidate-pass", "secondary_area_id": "area-1", "candidate_type": "average", "qa_pass": True},
            {"topology_candidate_id": "candidate-fail", "secondary_area_id": "area-1", "candidate_type": "weak", "qa_pass": False},
        ]
    ).to_parquet(root / "base_powerflow_results.parquet")
    pd.DataFrame(
        [
            {"topology_candidate_id": "candidate-pass", "secondary_area_id": "area-1", "candidate_type": "average"},
            {"topology_candidate_id": "candidate-fail", "secondary_area_id": "area-1", "candidate_type": "weak"},
        ]
    ).to_parquet(root / "topology_candidates.parquet")

    meta = _phase39_topology_metadata_from_summary(
        implementation_root=tmp_path,
        topology_root=root,
        reports_root=root,
        topology_snapshot_id="phase39",
        summary={},
    )

    assert meta["topology_source"] == PHASE39_TOPOLOGY_SOURCE
    assert meta["phase39_consumable_candidate_ids"] == ["candidate-pass"]
    assert meta["phase39_candidate_types"] == {"candidate-pass": "average"}


def test_phase39_controlled_manifest_respects_family_and_candidate_limits() -> None:
    candidates = pd.DataFrame(
        [
            {"topology_candidate_id": "candidate-a", "secondary_area_id": "area-a", "candidate_type": "average"},
            {"topology_candidate_id": "candidate-b", "secondary_area_id": "area-b", "candidate_type": "weak"},
        ]
    )
    demands = pd.DataFrame(
        [
            {"secondary_area_id": "area-a", "demand_type": "residential_cluster", "p_base_kw": 10.0, "p_ev_capacity_kw": 0.0},
            {"secondary_area_id": "area-b", "demand_type": "residential_cluster", "p_base_kw": 20.0, "p_ev_capacity_kw": 0.0},
        ]
    )

    manifest = _build_phase39_scenario_manifest(
        bridge_frames={"phase3_9_candidates": candidates, "phase3_9_demand_points": demands},
        scenario_batch_id="batch",
        bridge_snapshot_id="bridge",
        topology_snapshot_id="phase39",
        topology_source=PHASE39_TOPOLOGY_SOURCE,
        topology_truth_status="representative",
        route_truth_status="not_cable_truth",
        topology_consumed=True,
        graph_snapshot_id="graph",
        canonical_snapshot_id="canonical",
        target_count=3,
        horizon_steps=2,
        time_resolution_minutes=30,
        scenario_families=["base_no_ev", "current_known_ev", "public_ev_pressure_low"],
        max_topology_candidates=1,
    )

    assert manifest["topology_candidate_id"].nunique() == 1
    assert set(manifest["topology_candidate_id"]) == {"candidate-b"}
    assert manifest["scenario_family"].tolist() == ["base_no_ev", "current_known_ev", "public_ev_pressure_low"]


def test_phase39_controlled_manifest_prefers_distinct_secondary_areas_when_limited() -> None:
    candidates = pd.DataFrame(
        [
            {"topology_candidate_id": "candidate-a-1", "secondary_area_id": "area-a", "candidate_type": "average"},
            {"topology_candidate_id": "candidate-a-2", "secondary_area_id": "area-a", "candidate_type": "weak"},
            {"topology_candidate_id": "candidate-b-1", "secondary_area_id": "area-b", "candidate_type": "average"},
            {"topology_candidate_id": "candidate-b-2", "secondary_area_id": "area-b", "candidate_type": "weak"},
        ]
    )
    demands = pd.DataFrame(
        [
            {"secondary_area_id": "area-a", "demand_type": "public_ev", "p_base_kw": 1.0, "p_ev_capacity_kw": 50.0},
            {"secondary_area_id": "area-b", "demand_type": "public_ev", "p_base_kw": 1.0, "p_ev_capacity_kw": 40.0},
        ]
    )

    manifest = _build_phase39_scenario_manifest(
        bridge_frames={"phase3_9_candidates": candidates, "phase3_9_demand_points": demands},
        scenario_batch_id="batch",
        bridge_snapshot_id="bridge",
        topology_snapshot_id="phase39",
        topology_source=PHASE39_TOPOLOGY_SOURCE,
        topology_truth_status="representative",
        route_truth_status="not_cable_truth",
        topology_consumed=True,
        graph_snapshot_id="graph",
        canonical_snapshot_id="canonical",
        target_count=4,
        horizon_steps=2,
        time_resolution_minutes=30,
        scenario_families=["base_no_ev", "public_ev_pressure_low"],
        max_topology_candidates=2,
    )

    assert manifest["secondary_area_id"].nunique() == 2
    assert set(manifest["topology_candidate_id"]) == {"candidate-a-1", "candidate-b-1"}


def test_line_exports_include_currents_and_recomputed_loading() -> None:
    pp = pytest.importorskip("pandapower")

    net = pp.create_empty_network()
    b1 = pp.create_bus(net, vn_kv=0.4, name="b1")
    b2 = pp.create_bus(net, vn_kv=0.4, name="b2")
    pp.create_ext_grid(net, bus=b1)
    line_idx = pp.create_line_from_parameters(
        net,
        from_bus=b1,
        to_bus=b2,
        length_km=0.1,
        r_ohm_per_km=0.2,
        x_ohm_per_km=0.08,
        c_nf_per_km=0.0,
        max_i_ka=0.2,
        name="line-1",
    )
    pp.create_load(net, bus=b2, p_mw=0.02, q_mvar=0.004)
    pp.runpp(net, numba=False)
    built = BuiltNetwork(
        network_id="candidate-1",
        net=net,
        bus_lookup={"b1": b1, "b2": b2},
        base_load_indices=[],
        base_load_p_mw=[],
        base_load_q_mvar=[],
        build_notes=[],
        line_metadata=pd.DataFrame(
            [
                {
                    "pandapower_line_index": line_idx,
                    "line_ref": "line-1",
                    "source_class": "phase3_9_candidate",
                    "voltage_layer": "LV",
                    "installation_type": "underground",
                }
            ]
        ),
    )
    scenario = pd.Series(
        {
            "scenario_batch_id": "batch",
            "scenario_id": "scenario-1",
            "topology_candidate_id": "candidate-1",
            "candidate_type": "average",
            "secondary_area_id": "area-1",
            "ukpn_region_id": "area-1",
            "simbench_network_id": "candidate-1",
        }
    )
    rows = _extract_line_step_results(
        net,
        built,
        scenario,
        pd.Series({"step": 0, "time_utc": "2026-01-15T00:00:00Z"}),
        "base",
        True,
    )
    frame = pd.DataFrame(rows)

    assert {"i_from_ka", "i_to_ka", "i_ka", "max_i_ka", "p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar", "loading_percent"}.issubset(frame.columns)
    assert _line_loading_exports_are_consistent(frame)
    assert frame["topology_candidate_id"].iloc[0] == "candidate-1"
