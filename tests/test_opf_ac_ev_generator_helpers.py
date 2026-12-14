from __future__ import annotations

import numpy as np
import pandas as pd

from implementation_root.solver.run_pylovo_backbone_uprn_simbench_opf_ac_ev_labels import (
    align_injection_node_ids,
    annotate_opf_eligibility,
    build_ev_availability,
    build_radial_model_inputs,
    compute_per_unit_base,
    filter_scenarios_for_opf_eligibility,
    OpfConstraintPolicy,
    select_scenarios,
    solve_all48_radial_branch_flow_socp,
)


def _nodes() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "electrical_node_id": "root",
                "secondary_area_id": "area",
                "node_type": "transformer",
                "vn_kv": 0.4,
                "p_ev_capacity_kw": 0.0,
            },
            {
                "electrical_node_id": "n1",
                "secondary_area_id": "area",
                "node_type": "service_terminal",
                "vn_kv": 0.4,
                "p_ev_capacity_kw": 22.0,
            },
            {
                "electrical_node_id": "n2",
                "secondary_area_id": "area",
                "node_type": "service_terminal",
                "vn_kv": 0.4,
                "p_ev_capacity_kw": 7.4,
            },
        ]
    )


def _radial_edges() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "electrical_edge_id": "e_root_n1",
                "from_node_id": "root",
                "to_node_id": "n1",
                "secondary_area_id": "area",
                "length_km": 0.1,
                "r_ohm_per_km": 0.1,
                "x_ohm_per_km": 0.08,
                "max_i_ka": 0.4,
            },
            {
                "electrical_edge_id": "e_n1_n2",
                "from_node_id": "n1",
                "to_node_id": "n2",
                "secondary_area_id": "area",
                "length_km": 0.2,
                "r_ohm_per_km": 0.12,
                "x_ohm_per_km": 0.09,
                "max_i_ka": 0.3,
            },
        ]
    )


def test_per_unit_conversion_matches_hand_calculation():
    base = compute_per_unit_base(transformer_kva=500.0, v_base_kv=0.4)

    assert base.s_base_mva == 1.0
    assert abs(base.z_base_ohm - 0.16) < 1e-12
    assert abs(base.i_base_ka - (1.0 / (np.sqrt(3.0) * 0.4))) < 1e-12


def test_radial_model_inputs_orient_and_convert_edges():
    model = build_radial_model_inputs(_nodes(), _radial_edges(), transformer_kva=500.0)

    assert model["applicable"] is True
    assert model["checks"]["is_radial"] is True
    assert model["root_id"] == "root"
    assert model["node_ids"][model["root_idx"]] == "root"
    assert len(model["edge_ids"]) == 2
    assert model["parent_idx"].tolist()[0] == model["node_index"]["root"]
    assert model["child_idx"].tolist()[0] == model["node_index"]["n1"]
    assert model["r_pu"][0] > 0
    assert model["i_limit_pu_sq"][0] > 0


def test_radial_model_inputs_reject_cycle_in_strict_mode():
    edges = pd.concat(
        [
            _radial_edges(),
            pd.DataFrame(
                [
                    {
                        "electrical_edge_id": "cycle",
                        "from_node_id": "n2",
                        "to_node_id": "root",
                        "secondary_area_id": "area",
                        "length_km": 0.1,
                        "r_ohm_per_km": 0.1,
                        "x_ohm_per_km": 0.08,
                        "max_i_ka": 0.4,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    model = build_radial_model_inputs(_nodes(), edges, transformer_kva=500.0, radialization_mode="strict")

    assert model["applicable"] is False
    assert model["checks"]["is_radial"] is False


def test_radial_model_inputs_radializes_connected_representative_cycle():
    edges = pd.concat(
        [
            _radial_edges(),
            pd.DataFrame(
                [
                    {
                        "electrical_edge_id": "cycle",
                        "from_node_id": "n2",
                        "to_node_id": "root",
                        "secondary_area_id": "area",
                        "length_km": 0.1,
                        "r_ohm_per_km": 0.1,
                        "x_ohm_per_km": 0.08,
                        "max_i_ka": 0.4,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    model = build_radial_model_inputs(_nodes(), edges, transformer_kva=500.0, radialization_mode="auto_spanning_tree")

    assert model["applicable"] is True
    assert model["checks"]["is_radial"] is False
    assert model["checks"]["radialized_for_socp"] is True
    assert model["checks"]["ignored_extra_edge_count"] == 1
    assert len(model["ignored_edge_ids"]) == 1
    assert set(model["ignored_edge_ids"]).issubset({"cycle", "e_n1_n2", "e_root_n1"})


def test_availability_uses_observed_terminal_windows_by_default():
    injections = pd.DataFrame(
        [
            {
                "scenario_id": "s1",
                "secondary_area_id": "area",
                "electrical_node_id": "n1",
                "time_index": 0,
                "injection_type": "base_calibrated_load",
                "p_kw": 3.0,
                "q_kvar": 1.0,
                "controllable": False,
                "synthetic_ev_session": False,
                "power_factor": 0.97,
                "session_ids_json": "",
            },
            {
                "scenario_id": "s1",
                "secondary_area_id": "area",
                "electrical_node_id": "n1",
                "time_index": 1,
                "injection_type": "public_ev",
                "p_kw": 11.0,
                "q_kvar": 2.7,
                "controllable": True,
                "synthetic_ev_session": True,
                "power_factor": 0.97,
                "session_ids_json": '["session-a"]',
            },
        ]
    )

    availability = build_ev_availability(
        _nodes(),
        injections,
        ["root", "n1", "n2"],
        expected_steps=3,
        availability_mode="session_aware_then_terminal_aggregate",
    )

    n1_idx = 1
    assert availability["base_p_kw"][n1_idx, 0] == 3.0
    assert availability["ev_orig_kw"][n1_idx, 1] == 11.0
    assert availability["ev_cap_kw"][n1_idx, 0] == 0.0
    assert availability["ev_cap_kw"][n1_idx, 1] == 22.0
    assert availability["availability_model"] == "session_aware"
    assert availability["session_window_enforced"] is True


def test_align_injection_node_ids_repairs_recovered_topology_prefix_mismatch():
    nodes = pd.DataFrame(
        [
            {
                "electrical_node_id": "new_candidate:lv_transformer_bus",
                "secondary_area_id": "area",
                "node_type": "transformer",
            },
            {
                "electrical_node_id": "new_candidate:service_terminal:000",
                "secondary_area_id": "area",
                "node_type": "service_terminal",
            },
        ]
    )
    injections = pd.DataFrame(
        [
            {
                "electrical_node_id": "old_candidate:lv_transformer_bus",
                "time_index": 0,
                "injection_type": "public_ev",
                "p_kw": 10.0,
                "q_kvar": 2.5,
                "controllable": True,
                "synthetic_ev_session": True,
            },
            {
                "electrical_node_id": "old_candidate:service_terminal:000",
                "time_index": 0,
                "injection_type": "base_calibrated_load",
                "p_kw": 2.0,
                "q_kvar": 0.5,
                "controllable": False,
                "synthetic_ev_session": False,
            },
        ]
    )

    aligned, report = align_injection_node_ids(nodes, injections)

    assert report["remapped_node_count"] == 2
    assert set(aligned["electrical_node_id"]) == {
        "new_candidate:lv_transformer_bus",
        "new_candidate:service_terminal:000",
    }


def test_radial_model_inputs_drops_disconnected_unloaded_component_when_required_nodes_are_connected():
    nodes = pd.concat(
        [
            _nodes(),
            pd.DataFrame(
                [
                    {
                        "electrical_node_id": "unused_a",
                        "secondary_area_id": "area",
                        "node_type": "service_terminal",
                        "vn_kv": 0.4,
                        "p_ev_capacity_kw": 0.0,
                    },
                    {
                        "electrical_node_id": "unused_b",
                        "secondary_area_id": "area",
                        "node_type": "service_terminal",
                        "vn_kv": 0.4,
                        "p_ev_capacity_kw": 0.0,
                    },
                ]
            ),
        ],
        ignore_index=True,
    )
    edges = pd.concat(
        [
            _radial_edges(),
            pd.DataFrame(
                [
                    {
                        "electrical_edge_id": "unused_edge",
                        "from_node_id": "unused_a",
                        "to_node_id": "unused_b",
                        "secondary_area_id": "area",
                        "length_km": 0.01,
                        "r_ohm_per_km": 0.1,
                        "x_ohm_per_km": 0.08,
                        "max_i_ka": 0.1,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    model = build_radial_model_inputs(
        nodes,
        edges,
        transformer_kva=500.0,
        radialization_mode="auto_spanning_tree",
        required_node_ids={"root", "n1", "n2"},
    )

    assert model["applicable"] is True
    assert model["checks"]["dropped_disconnected_unloaded_node_count"] == 2
    assert set(model["node_ids"]) == {"root", "n1", "n2"}


def test_mixed_sampling_keeps_stress_and_safe_controls():
    manifest = pd.DataFrame(
        {
            "scenario_id": [f"s{i}" for i in range(6)],
            "secondary_area_id": ["a"] * 6,
            "scenario_family": ["f"] * 6,
            "stress_training": [False, False, True, True, True, False],
        }
    )
    labels = pd.DataFrame(
        {
            "scenario_id": [f"s{i}" for i in range(6)],
            "primary_class_canonical": ["SAFE", "SAFE", "NEAR", "VIOLATION", "INFEASIBLE", "SAFE"],
            "primary_subclass": ["SAFE-1", "SAFE-2", "NEAR-1", "VIOLATION-1", "INFEASIBLE", "SAFE-3"],
        }
    )
    injections = pd.DataFrame(
        {
            "scenario_id": ["s0", "s1", "s2", "s3", "s4", "s5"],
            "injection_type": ["public_ev"] * 6,
            "synthetic_ev_session": [True] * 6,
            "controllable": [True] * 6,
            "p_kw": [50, 20, 10, 10, 10, 5],
        }
    )

    selected = select_scenarios(
        manifest,
        labels,
        injections,
        sampling_strategy="mixed_opf_training",
        max_scenarios=5,
    )

    assert len(selected) == 5
    assert set(selected["primary_class_canonical"]) >= {"SAFE", "NEAR", "VIOLATION", "INFEASIBLE"}


def test_opf_eligibility_filter_defers_known_bad_topology_areas():
    scenarios = pd.DataFrame(
        {
            "scenario_id": ["bad", "good"],
            "secondary_area_id": [
                "phase3_9_secondary_area:LPN-S000000040007",
                "phase3_9_secondary_area:LPN-S000000040001",
            ],
        }
    )

    filtered, annotated = filter_scenarios_for_opf_eligibility(
        scenarios,
        skip_known_bad_areas=True,
    )

    assert filtered["scenario_id"].tolist() == ["good"]
    statuses = dict(zip(annotated["scenario_id"], annotated["opf_eligibility_status"]))
    assert statuses["bad"] == "deferred_topology_not_connected"
    assert statuses["good"] == "eligible_for_socp"


def test_opf_eligibility_manual_only_area_filter_is_explicit():
    scenarios = pd.DataFrame(
        {
            "scenario_id": ["s1", "s2"],
            "secondary_area_id": [
                "phase3_9_secondary_area:LPN-S000000040001",
                "phase3_9_secondary_area:LPN-S000000040002",
            ],
        }
    )

    annotated = annotate_opf_eligibility(
        scenarios,
        only_area_ids=["LPN-S000000040002"],
    )

    statuses = dict(zip(annotated["scenario_id"], annotated["opf_eligibility_status"]))
    assert statuses["s1"] == "deferred_not_in_requested_area_filter"
    assert statuses["s2"] == "eligible_for_socp"


def test_all48_socp_reports_transformer_slack_diagnostics_when_solved():
    scenario = pd.Series(
        {
            "scenario_id": "s1",
            "secondary_area_id": "area",
            "scenario_family": "unit",
            "primary_class_canonical": "NEAR",
            "primary_subclass": "NEAR-1",
        }
    )
    injections = pd.DataFrame(
        [
            {
                "scenario_id": "s1",
                "secondary_area_id": "area",
                "electrical_node_id": "n1",
                "time_index": time_index,
                "injection_type": "public_ev",
                "p_kw": 11.0,
                "q_kvar": 2.75,
                "controllable": True,
                "synthetic_ev_session": True,
                "power_factor": 0.97,
                "session_ids_json": '["session-a"]',
            }
            for time_index in range(3)
        ]
    )

    frames = solve_all48_radial_branch_flow_socp(
        scenario=scenario,
        area_nodes=_nodes(),
        area_edges=_radial_edges(),
        scenario_injections=injections,
        transformer_kva=500.0,
        source_vm_pu=1.02,
        expected_steps=3,
        time_step_hours=0.5,
        policy=OpfConstraintPolicy(),
        availability_mode="session_aware_then_terminal_aggregate",
        solver_timeout_seconds=60,
        write_post_pf_details=False,
        radialization_mode="auto_spanning_tree",
    )

    objectives = frames["opf_ac_objective_labels.parquet"]
    assert "transformer_slack_norm" in objectives.columns
    assert "transformer_slack_max_pu" in objectives.columns
    assert objectives["transformer_slack_norm"].notna().all()
