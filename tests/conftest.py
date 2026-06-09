"""Shared pytest policy for source-only and restored-artifact verification."""

from __future__ import annotations

import os

import pytest


ARTIFACT_MODULES = {
    "test_evside_live_checkpoint.py",
    "test_phase39_dashboard_topology_visualization.py",
    "test_phase39_rehearsal_dashboard_lake.py",
    "test_phase3_5_topology_materialization.py",
    "test_phase3_6_synthetic_cables.py",
    "test_phase3_7_road_constrained_cables.py",
    "test_phase3_8_electrical_topology.py",
    "test_phase4_scenario_solver.py",
    "test_phase5_validation.py",
}

ARTIFACT_TESTS = {
    ("test_final_dashboard_and_gnn.py", "test_final_dashboard_payload_lazy_contract"),
    ("test_final_dashboard_and_gnn.py", "test_gnn_export_contract"),
    ("test_identity_preservation.py", "test_depot_identity_crosswalk_completeness"),
    ("test_identity_preservation.py", "test_depot_geographic_coordinates_loaded"),
    ("test_phase3_9_preflight.py", "test_phase3_9_imports_and_preflight_runs"),
    ("test_phase3_bridge_repair.py", "test_deleted_depot_excluded"),
    ("test_phase3_bridge_repair.py", "test_confidence_scores_not_uniform"),
    ("test_phase3_bridge_repair.py", "test_site_name_not_panel_name"),
    ("test_phase3_bridge_repair.py", "test_brand_a_telematics_integrated"),
    ("test_phase3_bridge_repair.py", "test_depot_inventory_consistency"),
    ("test_phase3_bridge_repair.py", "test_deleted_depot_filtering"),
}


def _artifact_tests_enabled() -> bool:
    return os.getenv("GEAS_RUN_ARTIFACT_TESTS", "").strip().lower() in {"1", "true", "yes", "on"}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Label external-artifact tests and skip them in a source-only checkout."""

    enabled = _artifact_tests_enabled()
    skip = pytest.mark.skip(
        reason="requires restored GEAS datasets/runtime artifacts; set GEAS_RUN_ARTIFACT_TESTS=1 after restore"
    )
    marker = pytest.mark.artifact_integration
    for item in items:
        module_name = item.path.name
        needs_artifacts = module_name in ARTIFACT_MODULES or (module_name, item.name) in ARTIFACT_TESTS
        if not needs_artifacts:
            if item.get_closest_marker("artifact_integration") is None:
                continue
        else:
            item.add_marker(marker)
        if not enabled:
            item.add_marker(skip)
