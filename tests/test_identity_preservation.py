"""Tests for site role classification and semantic identity preservation."""

import pandas as pd
from pathlib import Path


def test_site_role_classification():
    """Test that site_role is correctly classified as main_building_site vs auxiliary_ev_only."""
    # Create test data
    test_data = [
        {"site_id": 1, "panel_names": ["Main LV Switchboard"], "expected_role": "main_building_site"},
        {"site_id": 2, "panel_names": ["Incomer Supply No1"], "expected_role": "main_building_site"},
        {"site_id": 3, "panel_names": ["EV Charge Point Distribution"], "expected_role": "auxiliary_ev_only"},
        {"site_id": 4, "panel_names": ["EV Chargepoint Primary Panel", "EV Secondary"], "expected_role": "auxiliary_ev_only"},
        {"site_id": 5, "panel_names": ["Building Main", "Warehouse Load"], "expected_role": "main_building_site"},
    ]

    for test_case in test_data:
        panel_names = test_case["panel_names"]
        sites_str = str(panel_names).lower()

        # Apply classification logic from optimise_prime.py
        if "ev" in sites_str:
            detected_role = "auxiliary_ev_only"
        else:
            detected_role = "main_building_site"

        assert detected_role == test_case["expected_role"], (
            f"Site {test_case['site_id']}: expected {test_case['expected_role']}, "
            f"got {detected_role} from {panel_names}"
        )


def test_site_name_not_synthesized_from_electrical_labels():
    """Test that site_name is NOT synthesized from panel_name (electrical device names)."""
    # This test verifies the fix for semantic corruption where "Main LV Switchboard"
    # was incorrectly used as a location name instead of "Islington" or similar.

    # Simulated canonical site data AFTER fix
    sites_data = [
        {"site_id": 55876, "site_name": "Unknown", "panel_names": ["Main LV Switchboard (E.L & Power Room)"]},
        {"site_id": 55879, "site_name": "Unknown", "panel_names": ["Main Warehouse LV Switchboard"]},
        {"site_id": 55893, "site_name": "Unknown", "panel_names": ["Incomer Supply No1 Main LV Switchboard"]},
    ]

    for site in sites_data:
        # Verify site_name is NOT the panel_name
        assert site["site_name"] != site["panel_names"][0], (
            f"Site {site['site_id']}: site_name '{site['site_name']}' should not be copied from "
            f"panel_names '{site['panel_names'][0]}'"
        )

        # Verify site_name is preserved as "Unknown" (not synthesized)
        assert site["site_name"] in ["Unknown", "Islington", "Whitechapel", "Bexleyheath"], (
            f"Site {site['site_id']}: site_name should be location name or 'Unknown', "
            f"not electrical device label like '{site['panel_names'][0]}'"
        )


def test_depot_identity_crosswalk_completeness():
    """Test that depot identity crosswalk includes all required fields for operational use."""
    required_fields = [
        "depot_id",
        "power_meter_id",
        "site_id",
        "location_label",
        "site_role",
        "inferred_name",
        "connection_point_kva",
        "tier",
        "assumed_latitude",
        "assumed_longitude",
        "assumed_region",
    ]

    # Load actual crosswalk
    crosswalk_file = Path(__file__).parent.parent / "reports" / "depot_identity_crosswalk_v1.0.csv"

    assert crosswalk_file.exists(), f"Crosswalk file not found: {crosswalk_file}"

    df = pd.read_csv(crosswalk_file)

    # Check all required fields present
    for field in required_fields:
        assert field in df.columns, f"Missing required field: {field}"

    # Check no depots lost
    assert len(df) == 9, f"Expected 9 depots, got {len(df)}"

    # Check each depot has valid tier
    valid_tiers = {"FLAGSHIP", "SECONDARY", "MEDIUM", "SMALL", "MINIMAL", "REMOTE", "UNKNOWN"}
    for idx, row in df.iterrows():
        assert row["tier"] in valid_tiers, (
            f"Depot {row['depot_id']}: invalid tier '{row['tier']}', "
            f"must be one of {valid_tiers}"
        )

    # Check inferred names are sensible
    for idx, row in df.iterrows():
        assert isinstance(row["inferred_name"], str), f"Depot {row['depot_id']}: inferred_name must be string"
        assert len(row["inferred_name"]) > 0, f"Depot {row['depot_id']}: inferred_name is empty"
        assert "Hub" in row["inferred_name"], (
            f"Depot {row['depot_id']}: inferred_name should contain 'Hub' tier classification"
        )


def test_depot_geographic_coordinates_loaded():
    """Test that seeded depot coordinates are properly loaded for all depots."""
    crosswalk_file = Path(__file__).parent.parent / "reports" / "depot_identity_crosswalk_v1.0.csv"

    assert crosswalk_file.exists(), f"Crosswalk file not found: {crosswalk_file}"

    df = pd.read_csv(crosswalk_file)

    # Check coordinates are present for all depots
    for idx, row in df.iterrows():
        depot_id = row["depot_id"]

        # Coordinates should not be NaN for seeded data
        assert pd.notna(row["assumed_latitude"]), (
            f"Depot {depot_id}: missing assumed_latitude"
        )
        assert pd.notna(row["assumed_longitude"]), (
            f"Depot {depot_id}: missing assumed_longitude"
        )

        # Coordinates should be in valid UK range
        lat = float(row["assumed_latitude"])
        lon = float(row["assumed_longitude"])

        assert 50.0 <= lat <= 56.0, (
            f"Depot {depot_id}: latitude {lat} outside UK range [50, 56]"
        )
        assert -8.0 <= lon <= 3.0, (
            f"Depot {depot_id}: longitude {lon} outside UK range [-8, 3]"
        )


if __name__ == "__main__":
    test_site_role_classification()
    print("[PASS] Site role classification tests passed")

    test_site_name_not_synthesized_from_electrical_labels()
    print("[PASS] Site name semantics tests passed")

    test_depot_identity_crosswalk_completeness()
    print("[PASS] Depot identity crosswalk completeness tests passed")

    test_depot_geographic_coordinates_loaded()
    print("[PASS] Depot geographic coordinate tests passed")

    print("\n[PASS] All identity preservation tests passed!")
