from __future__ import annotations

import pandas as pd

from implementation_root.scenario_factory.v3.pcc_assignment import (
    EVConnectionRequest,
    PCCCandidate,
    assign_station_to_pcc,
    build_pcc_assignments,
    expand_pcc_assignments_with_synthetic_candidates,
    connector_peak_kw,
    infer_station_type,
)


def test_mw_station_on_service_lateral_is_rejected() -> None:
    request = EVConnectionRequest(
        asset_id="station-001",
        station_type="rapid_hub",
        requested_peak_kw=1000.0,
        allow_depot_connection=True,
    )
    candidate = PCCCandidate(
        node_id="service-lateral-001",
        connection_role="service_lateral",
        max_connection_kw=2000.0,
        path_thermal_headroom_kw=2000.0,
        voltage_headroom_pu=0.04,
        is_service_lateral=True,
    )

    assignment = assign_station_to_pcc(request, [candidate])

    assert assignment.status == "rejected"
    assert any("service_lateral" in reason for reason in assignment.reasons)


def test_feasible_station_and_pcc_assignment_returns_utilisation_percent() -> None:
    request = EVConnectionRequest(
        asset_id="station-002",
        station_type="public",
        requested_peak_kw=7.4,
        secondary_area_id="area-1",
    )
    candidate = PCCCandidate(
        node_id="pcc-001",
        connection_role="service_lateral",
        max_connection_kw=22.0,
        path_thermal_headroom_kw=22.0,
        voltage_headroom_pu=0.04,
        is_service_lateral=True,
    )

    assignment = assign_station_to_pcc(request, [candidate])

    assert assignment.status == "assigned"
    assert assignment.utilisation_percent == 100.0 * 7.4 / 22.0


def test_rejection_reasons_are_written_in_assignment_frame() -> None:
    station_nodes = pd.DataFrame(
        [
            {
                "station_id": "station-big",
                "electrical_node_id": "node-big",
                "secondary_area_id": "area-1",
                "p_ev_capacity_kw": 5000.0,
                "x": 0.0,
                "y": 0.0,
            }
        ]
    )
    transformer_nodes = pd.DataFrame(
        [
            {
                "electrical_node_id": "tx-1",
                "secondary_area_id": "area-1",
                "x": 1.0,
                "y": 1.0,
            }
        ]
    )

    assignments = build_pcc_assignments(None, station_nodes, transformer_nodes)

    assert len(assignments) == 1
    assert assignments.iloc[0]["status"] == "rejected"
    assert "requested_peak_kw_above_depot_cap" in assignments.iloc[0]["reasons"]


def test_connector_peak_and_station_type_inference() -> None:
    connectors_json = '[{"power_kw": 50, "count": 2}]'

    assert connector_peak_kw(connectors_json) == 100.0
    assert infer_station_type(1000.0) == "rapid_hub"
    assert infer_station_type(7.4) == "public"


def test_synthetic_pcc_expansion_adds_flagged_candidates_for_areas_without_ev_stations() -> None:
    existing = pd.DataFrame(
        [
            {
                "asset_id": "existing-station",
                "station_type": "public",
                "requested_peak_kw": 22.0,
                "requested_energy_kwh": 30.0,
                "secondary_area_id": "area-existing",
                "source_node_id": "station-node",
                "source_dataset": "ukpn_public_ev_station_inventory",
                "pcc_node_id": "tx-existing",
                "connection_role": "secondary_pcc",
                "pcc_max_connection_kw": 250.0,
                "pcc_path_thermal_headroom_kw": 250.0,
                "pcc_voltage_headroom_pu": 0.05,
                "pcc_evidence_quality": "observed_station",
                "status": "assigned",
                "reasons": "",
                "utilisation_percent": 8.8,
            }
        ]
    )
    transformer_nodes = pd.DataFrame(
        [
            {
                "electrical_node_id": "tx-existing",
                "secondary_area_id": "area-existing",
                "x": 0.0,
                "y": 0.0,
            },
            {
                "electrical_node_id": "tx-empty",
                "secondary_area_id": "area-empty",
                "x": 1.0,
                "y": 1.0,
            },
            {
                "electrical_node_id": "tx-overloaded",
                "secondary_area_id": "area-overloaded",
                "x": 2.0,
                "y": 2.0,
            },
        ]
    )
    base_loads = pd.DataFrame(
        [
            {"secondary_area_id": "area-existing", "base_peak_kw": 50.0, "transformer_kva": 500.0},
            {"secondary_area_id": "area-empty", "base_peak_kw": 120.0, "transformer_kva": 500.0},
            {"secondary_area_id": "area-overloaded", "base_peak_kw": 490.0, "transformer_kva": 500.0},
        ]
    )

    expanded = expand_pcc_assignments_with_synthetic_candidates(
        existing,
        transformer_nodes=transformer_nodes,
        base_load_calibration=base_loads,
        only_areas_without_assigned=True,
    )

    synthetic = expanded[expanded["synthetic_candidate"].astype(bool)]
    assert set(synthetic["secondary_area_id"]) == {"area-empty"}
    assert {"synthetic_residential_home_ac", "synthetic_workplace_ac", "synthetic_public_dc"}.issubset(
        set(synthetic["station_type"])
    )
    assert synthetic["status"].eq("assigned").all()
    assert synthetic["source_dataset"].eq("scenario_factory_v3_synthetic_candidate_station").all()
    assert synthetic["connection_role"].eq("secondary_pcc").all()
    assert synthetic["pcc_path_thermal_headroom_kw"].min() > 0.0
    assert "area-overloaded" not in set(synthetic["secondary_area_id"])
