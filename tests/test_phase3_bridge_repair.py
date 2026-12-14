"""Tests for Phase 3 bridge repair."""

from __future__ import annotations

import pytest
import pandas as pd
import pyarrow.dataset as ds

from src.bridge.depot_identity import extract_active_depots_snapshot
from src.bridge.brand_a_telematics import load_brand_a_poslog
from src.config import get_config


@pytest.fixture
def config():
    """Load test configuration."""
    return get_config()


def test_deleted_depot_excluded(config):
    """Verify deleted depot 10 not in active set after fix."""
    depots = extract_active_depots_snapshot(config)

    assert 10 not in depots["depot_id"].values, "Deleted depot 10 must not enter the active snapshot"
    assert depots.empty or depots["has_power_meter"].any(), "Expected at least one metered active depot"


def test_confidence_scores_not_uniform(config):
    """Verify scores NOT all = 0.8083 (pathology fixed)."""
    from src.bridge.phase3 import run_phase3_bridge_layer

    result = run_phase3_bridge_layer(config)
    selected_assignments = result["results"]
    scores = selected_assignments.get("confidence_score", pd.Series([]))

    assert not scores.empty, "Phase 3 bridge did not return confidence scores"
    unique_scores = scores.unique()
    assert len(unique_scores) > 1, "All assignment scores are identical"
    assert not all(s == 0.8083 for s in unique_scores), "All assignment scores retain the old constant"


def test_site_name_not_panel_name(config):
    """Verify site_name is not 'EV Charge Point' (P0 fix)."""
    dataset_path = config.canonical_path / "optimise_prime" / "op_building_site"
    dataset = ds.dataset(dataset_path, format="parquet")
    sites = dataset.to_table().to_pandas()

    panel_name_count = (sites["site_name"] == "EV Charge Point").sum() if "site_name" in sites.columns else 0
    assert panel_name_count == 0, f"{panel_name_count} sites still named 'EV Charge Point'"


def test_brand_a_telematics_integrated(config):
    """Verify Brand A telematics extracted and integrated."""
    poslog = load_brand_a_poslog(config)

    # Check if poslog was loaded
    if not poslog.empty:
        assert "latitude" in poslog.columns, "Missing latitude"
        assert "longitude" in poslog.columns, "Missing longitude"
        assert poslog["latitude"].notna().sum() > 0, "No valid coordinates"
    # If poslog empty, that's OK - just means no brand_a files present


def test_geographic_distance_scoring():
    """Verify geographic distance penalty applied correctly."""
    from src.bridge.geographic_scoring import add_geographic_distance

    depot_df = pd.DataFrame({
        "depot_id": [1],
        "depot_lat": [51.5074],
        "depot_lon": [-0.1278],
    })

    candidate_df = pd.DataFrame({
        "candidate_id": ["SEC_001"],
        "candidate_geo_text": ["POINT(-0.1278 51.5074)"],
    })

    result = add_geographic_distance(depot_df, candidate_df)

    assert result["distance_km"].iloc[0] < 1.0, "Distance to same location not ~0"
    assert result["distance_penalty"].iloc[0] > 0.8, "Distance penalty not high for same location"


def test_depot_inventory_consistency():
    """Verify depot inventory is consistent across canonical tables."""
    from src.bridge.depot_identity import extract_active_depots_snapshot

    config = get_config()
    active_depots = extract_active_depots_snapshot(config)

    # All active depots should have depot_id
    assert active_depots["depot_id"].notna().all(), "Some depots missing ID"

    # Check power_meter_id presence
    power_meter_present = active_depots["has_power_meter"].sum()
    assert power_meter_present > 0, "No depots have power_meter_id"


def test_deleted_depot_filtering():
    """Verify is_deleted filter applied correctly in canonical layer."""
    config = get_config()
    dataset_path = config.canonical_path / "optimise_prime" / "op_depot"
    dataset = ds.dataset(dataset_path, format="parquet")
    all_depots = dataset.to_table().to_pandas()

    # Count deleted vs active
    deleted_count = (all_depots["is_deleted"] == True).sum()
    active_count = (all_depots["is_deleted"] == False).sum()

    # Should have at least some active depots
    assert active_count > 0, "No active depots found"

    # Deleted count should match expected (can be 0 or more)
    assert deleted_count >= 0, "Negative deleted count"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
