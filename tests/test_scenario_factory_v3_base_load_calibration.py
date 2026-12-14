from __future__ import annotations

import pandas as pd

from implementation_root.scenario_factory.v3.base_load_calibration import (
    calibrate_base_loads,
    parse_utilisation_band_midpoint,
    resolve_area_container_path,
)


def test_synthetic_area_frame_produces_calibration_rows() -> None:
    areas = pd.DataFrame(
        [
            {"secondary_area_id": "area-1", "customer_count": 10},
            {"secondary_area_id": "area-2", "uprn_count": 5},
        ]
    )

    calibration = calibrate_base_loads(areas)

    assert len(calibration) == 2
    assert {"base_peak_kw", "base_mean_kw", "daily_energy_kwh", "evidence_quality"}.issubset(
        calibration.columns
    )
    assert (calibration["base_peak_kw"] > 0).all()


def test_missing_utilisation_produces_profile_proxy() -> None:
    areas = pd.DataFrame(
        [{"secondary_area_id": "area-1", "secondary_site_id": "site-1", "customer_count": 20}]
    )

    calibration = calibrate_base_loads(areas, utilisation_frame=pd.DataFrame())

    row = calibration.iloc[0]
    assert row["evidence_quality"] == "profile_proxy"
    assert row["proxy_only"]
    assert not row["measured_load_claim"]


def test_utilisation_evidence_produces_alignment_error() -> None:
    areas = pd.DataFrame(
        [
            {
                "secondary_area_id": "area-1",
                "secondary_site_id": "site-1",
                "customer_count": 100,
                "transformer_kva": 500,
            }
        ]
    )
    utilisation = pd.DataFrame(
        [{"secondary_site_id": "site-1", "Utilisation Band": "40-60%", "Source": "Model"}]
    )

    calibration = calibrate_base_loads(areas, utilisation_frame=utilisation)

    row = calibration.iloc[0]
    assert row["evidence_quality"] == "ukpn_utilisation_calibrated"
    assert row["utilisation_midpoint_pct"] == 50.0
    assert row["utilisation_alignment_error"] > 0
    assert not row["measured_load_claim"]


def test_area_inventory_transformer_rating_is_accepted_as_v3_area_contract() -> None:
    areas = pd.DataFrame(
        [
            {
                "secondary_area_id": "area-1",
                "secondary_site_id": "site-1",
                "customer_count": 100,
                "transformer_rating": 500,
                "utilisation_band": "40-60%",
            }
        ]
    )

    calibration = calibrate_base_loads(areas, utilisation_frame=pd.DataFrame())

    row = calibration.iloc[0]
    assert row["evidence_quality"] == "ukpn_utilisation_calibrated"
    assert row["transformer_kva"] == 500
    assert row["base_peak_kw"] == 250


def test_electrical_nodes_base_load_proxy_is_accepted(tmp_path) -> None:
    nodes_path = tmp_path / "electrical_nodes.parquet"
    pd.DataFrame(
        [
            {"secondary_area_id": "area-1", "p_base_kw": 10.0, "customer_count_proxy": 4},
            {"secondary_area_id": "area-1", "p_base_kw": 5.0, "customer_count_proxy": 2},
        ]
    ).to_parquet(nodes_path, index=False)

    from implementation_root.scenario_factory.v3.base_load_calibration import _read_area_frame

    areas = _read_area_frame(nodes_path)
    calibration = calibrate_base_loads(areas, utilisation_frame=pd.DataFrame())

    row = calibration.iloc[0]
    assert row["secondary_area_id"] == "area-1"
    assert row["base_peak_kw"] == 15.0
    assert row["source_dataset"] == "topology_node_base_load_profile_proxy"


def test_resolver_falls_back_to_current_v3_area_inventory(tmp_path) -> None:
    snapshot = tmp_path / "snapshot=current_v3"
    snapshot.mkdir()
    expected = snapshot / "area_inventory.parquet"
    pd.DataFrame([{"secondary_area_id": "area-1"}]).to_parquet(expected, index=False)

    assert resolve_area_container_path(tmp_path) == expected


def test_resolver_accepts_direct_electrical_nodes_snapshot(tmp_path) -> None:
    expected = tmp_path / "electrical_nodes.parquet"
    pd.DataFrame(
        [
            {
                "secondary_area_id": "area-1",
                "p_base_kw": 12.5,
                "customer_count_proxy": 20,
            }
        ]
    ).to_parquet(expected, index=False)

    assert resolve_area_container_path(tmp_path) == expected


def test_smart_meter_evidence_beats_profile_proxy_without_profile_measured_claim() -> None:
    areas = pd.DataFrame(
        [{"secondary_area_id": "area-1", "secondary_site_id": "site-1", "customer_count": 20}]
    )
    smart_meter = pd.DataFrame(
        [
            {"secondary_substation_id": "site-1", "total_consumption_active_import": 50000},
            {"secondary_substation_id": "site-1", "total_consumption_active_import": 60000},
        ]
    )

    calibration = calibrate_base_loads(areas, smart_meter_frame=smart_meter)

    row = calibration.iloc[0]
    assert row["evidence_quality"] == "measured"
    assert row["base_peak_kw"] == 120.0
    assert row["measured_load_claim"]
    assert not row["proxy_only"]


def test_utilisation_band_midpoint_parser_handles_ukpn_labels() -> None:
    assert parse_utilisation_band_midpoint("20-40%") == 30.0
    assert parse_utilisation_band_midpoint("120% +") == 130.0
    assert parse_utilisation_band_midpoint(None) is None
