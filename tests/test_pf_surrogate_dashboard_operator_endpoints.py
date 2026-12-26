import json
import hashlib
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from scripts.serve_pf_surrogate_dashboard import (
    AreaCache,
    AuthManager,
    ScenarioCoverageRepository,
    SimulationJobManager,
    _normalize_project_path,
    _object_detail_payload,
    _opf_scenario_overlay,
    _opf_status,
    _public_job_for_session,
    _safe_key,
)


def test_policy_paths_resolve_windows_relative_entries_on_every_host(monkeypatch, tmp_path):
    from scripts import serve_pf_surrogate_dashboard as support

    monkeypatch.setattr(support, "PROJECT_ROOT", tmp_path)
    parts = ("data", "digital_twin_outputs", "zip_intake", "run_" + "x" * 145, "solver", "snapshot_" + "y" * 100)
    windows_path = chr(92).join(parts)
    assert _normalize_project_path(windows_path) == tmp_path.joinpath(*parts)


def test_area_cache_loads_each_area_once_under_concurrent_requests():
    cache = AreaCache.__new__(AreaCache)
    cache.max_areas = 8
    cache.key_to_area = {"area-a": "area-a"}
    cache._cache = OrderedDict()
    cache._cache_lock = threading.RLock()
    load_count = 0
    load_count_lock = threading.Lock()

    def load_area(area_id):
        nonlocal load_count
        with load_count_lock:
            load_count += 1
        time.sleep(0.05)
        return {"area_id": area_id}

    cache._load_area = load_area
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(cache.get_area_bundle, ["area-a"] * 4))

    assert load_count == 1
    assert results == [{"area_id": "area-a"}] * 4


def test_guest_session_is_signed_and_excludes_admin_permissions(tmp_path):
    auth = AuthManager(tmp_path / "auth.json")
    session = auth.guest_session()

    assert session["role"] == "guest"
    assert session["authSource"] == "guest"
    assert "read:dashboard" in session["permissions"]
    assert "read:grid" in session["permissions"]
    assert "read:ev" in session["permissions"]
    assert "read:raw" not in session["permissions"]
    assert "read:qa" not in session["permissions"]
    assert "simulate" not in session["permissions"]

    verified = auth.verify_token(session["token"])
    assert verified["operatorId"] == "GUEST_DEMO"
    assert auth.has_permission(verified, "read:dashboard") is True
    assert auth.has_permission(verified, "read:raw") is False
    assert auth.has_permission(verified, "simulate") is False


class _FakeCache:
    key_to_area = {"area-a": "area-a"}

    def __init__(self):
        self.station_metadata = {
            "station-1": {
                "station_id": "station-1",
                "name": "Test Station",
                "operator": "TestCo",
                "address": "1 Grid Street",
                "total_devices": 2,
                "connectors": [
                    {"connector_type": "CCS", "rated_kw": 50},
                    {"connector_type": "Type 2", "rated_kw": 22},
                ],
            }
        }

    def get_area_bundle(self, region_key):
        assert region_key == "area-a"
        return {
            "area_id": "area-a",
            "topology": {
                "electrical_nodes": pd.DataFrame([
                    {
                        "electrical_node_id": "bus-1",
                        "synthetic_bus_id": "bus-1",
                        "station_id": "station-1",
                        "asset_id": "station-1",
                        "asset_type": "public_ev_station",
                        "node_type": "asset_pcc",
                        "nominal_voltage_kv": 0.4,
                        "latitude": 51.5,
                        "longitude": -0.1,
                        "p_base_kw": 20,
                        "q_base_kvar": 4,
                        "p_ev_capacity_kw": 100,
                        "truth_status": "representative",
                    }
                ]),
                "electrical_edges": pd.DataFrame([
                    {
                        "electrical_edge_id": "edge-1",
                        "synthetic_cable_id": "edge-1",
                        "from_synthetic_bus_id": "root",
                        "to_synthetic_bus_id": "bus-1",
                        "edge_type": "cable",
                        "route_length_km": 0.1,
                        "max_i_ka": 0.2,
                    }
                ]),
                "transformer_links": pd.DataFrame(),
                "service_terminals": pd.DataFrame(),
            },
        }

    def _scenario_payload(self, region_key, safe_scenario_id, *, detail_level):
        assert detail_level == "full"
        return {
            "scenario_id": safe_scenario_id,
            "bus_step_results": [
                {"step": step, "synthetic_bus_id": "bus-1", "vm_pu": 0.99 - step * 0.0001}
                for step in range(48)
            ],
            "asset_step_loads": [
                {"step": step, "asset_id": "station-1", "synthetic_bus_id": "bus-1", "active_power_kw": 10 + step, "reactive_power_kvar": 2}
                for step in range(48)
            ],
            "line_step_results": [],
            "trafo_step_results": [],
            "raw_tables": {"injection_timeseries": []},
        }


def _coverage_record(region_key, scenario_id, family, status="support_backed", support=True):
    return {
        "schema_version": "final_twin.pf_support_coverage.v1",
        "status": status,
        "safe_to_load": bool(support),
        "support_payload_available": bool(support),
        "region_key": region_key,
        "secondary_area_id": "phase3_9_secondary_area:LPN-S000000006019",
        "requested_scenario_id": scenario_id,
        "resolved_scenario_id": scenario_id,
        "safe_scenario_id": _safe_key(scenario_id),
        "scenario_family": family,
        "scenario_truth_status": "solved_pf_summary_only",
        "pf_converged": True,
        "label_valid": True,
        "label_valid_for_gnn": True,
        "qa_pass": True,
        "invalid_reason": None,
        "chunks": {
            "injections": {"available": support, "row_count": 48 if support else 0, "finite_value_count": 48 if support else 0, "chunk_count": 12 if support else 0, "missing_reason": None if support else "no_injection_rows"},
            "pf_buses": {"available": support, "row_count": 48 if support else 0, "finite_value_count": 48 if support else 0, "chunk_count": 48 if support else 0, "missing_reason": None if support else "no_pf_bus_rows"},
            "pf_edges": {"available": support, "row_count": 48 if support else 0, "finite_value_count": 48 if support else 0, "chunk_count": 48 if support else 0, "missing_reason": None if support else "no_pf_edge_rows"},
        },
        "advisory_context": {
            "status": "missing",
            "safe_for_live_advisory": False,
            "snapshot_id": None,
            "sequence_id": None,
            "match_status": "missing_exact_mapping",
        },
        "candidate_count": 1,
        "candidates": [],
        "message": "test",
        "generated_at": "2026-06-17T00:00:00+00:00",
    }


def _write_coverage_index(tmp_path):
    region = "phase3_9_secondary_area_LPN-S000000006019"
    records = [
        _coverage_record(region, "root::area::boundary_safe_2", "boundary_safe_2"),
        _coverage_record(region, "root::area::production_a", "production_a"),
        _coverage_record(region, "root::area::production_b", "production_b"),
        _coverage_record(region, "root::area::summary_only", "summary_only", status="summary_only", support=False),
    ]
    path = tmp_path / "coverage.json"
    path.write_text(json.dumps({
        "index_version": "final_twin_pf_support_coverage_v1",
        "schema_version": "final_twin.pf_support_coverage.v1",
        "summary": {"generated_at": "2026-06-17T00:00:00+00:00", "record_count": len(records)},
        "records": records,
    }), encoding="utf-8")
    return path, region, records


def test_scenario_coverage_resolver_exact_and_safe_key(tmp_path):
    path, region, records = _write_coverage_index(tmp_path)
    repo = ScenarioCoverageRepository(path)

    exact = repo.resolve(region, records[0]["resolved_scenario_id"])
    assert exact["status"] == "exact"
    assert exact["resolved_scenario_id"] == records[0]["resolved_scenario_id"]
    assert exact["safe_to_load"] is True

    safe = repo.resolve(region, records[0]["safe_scenario_id"])
    assert safe["status"] == "safe_key_exact"
    assert safe["resolved_scenario_id"] == records[0]["resolved_scenario_id"]


def test_scenario_coverage_resolver_short_family_and_ambiguity(tmp_path):
    path, region, _records = _write_coverage_index(tmp_path)
    repo = ScenarioCoverageRepository(path)

    resolved = repo.resolve(region, "boundary_safe_2")
    assert resolved["status"] == "resolved"
    assert resolved["coverage_status"] == "support_backed"
    assert resolved["candidate_count"] == 1

    ambiguous = repo.resolve(region, "production")
    assert ambiguous["status"] == "ambiguous"
    assert ambiguous["safe_to_load"] is False
    assert ambiguous["candidate_count"] == 2
    assert ambiguous["resolved_scenario_id"] is None


def test_scenario_coverage_summary_only_and_missing_index(tmp_path):
    path, region, _records = _write_coverage_index(tmp_path)
    repo = ScenarioCoverageRepository(path)

    coverage = repo.coverage(region, "summary_only")
    assert coverage["status"] == "summary_only"
    assert coverage["support_payload_available"] is False
    assert coverage["safe_to_load"] is False

    missing = ScenarioCoverageRepository(tmp_path / "missing.json").coverage(region, "anything")
    assert missing["status"] == "index_missing"
    assert missing["safe_to_load"] is False
    assert "build_pf_support_coverage_index.py" in missing["message"]


def test_object_detail_filters_by_role_and_hides_missing_fields():
    payload = _object_detail_payload(
        _FakeCache(),
        {"role": "ev_provider", "permissions": ["read:dashboard", "read:ev", "simulate"]},
        "area-a",
        "ev_station",
        "station-1",
        scenario_id="scenario-1",
        step=4,
        bundle_key="v3",
    )

    group_ids = [group["id"] for group in payload["field_groups"]]
    assert "ev_station" in group_ids
    assert "network" not in group_ids
    assert "raw_records" not in payload
    assert payload["availability"]["hidden_missing_fields"] is True
    rendered_values = [
        str(field["value"]).lower()
        for group in payload["field_groups"]
        for field in group["fields"]
    ]
    assert "n/a" not in rendered_values
    assert payload["series"]["voltage"][0]["vm_pu"] == 0.99


def test_object_detail_allows_raw_for_operator_admin_roles():
    payload = _object_detail_payload(
        _FakeCache(),
        {"role": "admin", "permissions": ["*"]},
        "area-a",
        "ev_station",
        "station-1",
        scenario_id="scenario-1",
        step=0,
        bundle_key="v3",
    )
    assert "raw_records" in payload
    assert payload["raw_records"]["full_match_counts"]["asset_step_loads"] == 48


def test_schedule_validation_normalizes_to_all48_and_requires_target(tmp_path):
    manager = SimulationJobManager(tmp_path, _FakeCache())
    validation = manager._validate_schedule(
        {"region_key": "area-a", "scenario_id": "scenario-1", "asset_id": "station-1"},
        [{"time_index": 2, "p_kw": 12.5, "q_kvar": 2.5}],
    )
    assert validation["errors"] == []
    assert len(validation["normalized_schedule_rows"]) == 48
    assert validation["normalized_schedule_rows"][2]["p_kw"] == 12.5
    assert validation["normalized_schedule_rows"][1]["p_kw"] == 0.0
    assert validation["warnings"]

    missing_target = manager._validate_schedule(
        {"region_key": "area-a", "scenario_id": "scenario-1"},
        [{"time_index": 2, "p_kw": 12.5, "q_kvar": 2.5}],
    )
    assert "asset_id or pcc_bus_id is required" in missing_target["errors"]


def test_opf_status_disables_controls_until_validated_outputs_exist(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    status = _opf_status(tmp_path, manifest_path)
    assert status["status"] == "disabled"
    assert status["opf_controls_enabled"] is False

    (tmp_path / "validated_worker_overlays" / "worker-a").mkdir(parents=True)
    status = _opf_status(tmp_path, manifest_path)
    assert status["status"] == "disabled"
    assert status["opf_controls_enabled"] is False

    artifact = tmp_path / "overlay.json"
    artifact_payload = {
        "schema_version": "final_twin.opf_overlay_artifact.v2",
        "source_kind": "opf_ac_pf_overlay",
        "capabilities": {
            "scenario_summary": True,
            "terminal_schedule": True,
            "constraint_timeline": True,
            "node_overlay": False,
            "edge_overlay": False,
        },
        "network_overlay_available": False,
        "schedule_timeline": [{"time_index": step} for step in range(48)],
        "constraint_timeline": [{"time_index": step} for step in range(48)],
    }
    artifact.write_text(json.dumps(artifact_payload, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    artifact_hash = f"sha256:{hashlib.sha256(artifact.read_bytes()).hexdigest()}"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "final_twin.opf_overlay_manifest.v2",
                "manifest_hash": "sha256:manifest",
                "summary": {"overlay_safe_count": 1},
                "records": [
                    {
                        "region_key": "area-a",
                        "pf_scenario_id": "scenario-1",
                        "safe_for_dashboard_overlay": True,
                        "artifact_uri": "overlay.json",
                        "artifact_hash": artifact_hash,
                        "capabilities": artifact_payload["capabilities"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    status = _opf_status(tmp_path, manifest_path)
    assert status["status"] == "available"
    assert status["opf_controls_enabled"] is True
    overlay = _opf_scenario_overlay("area-a", "scenario-1", manifest_path)
    assert overlay["status"] == "available"
    assert overlay["network_overlay_available"] is False
    assert len(overlay["schedule_timeline"]) == 48


def test_public_job_redacts_local_paths_for_non_raw_roles():
    job = {
        "job_id": "sim_1",
        "artifact_root": str(Path("A:/secret/local/path")),
        "result": {
            "state": "pass",
            "solver_root": str(Path("A:/secret/solver")),
            "scenario_root": str(Path("A:/secret/scenario")),
        },
    }
    public = _public_job_for_session(job, {"role": "ev_provider", "permissions": ["simulate"]})
    assert "artifact_root" not in public
    assert "solver_root" not in public["result"]
    assert "scenario_root" not in public["result"]
    assert public["paths_redacted"] is True

    operator_public = _public_job_for_session(job, {"role": "operator", "permissions": ["read:raw", "simulate"]})
    assert "artifact_root" not in operator_public
    assert operator_public["paths_redacted"] is True

    admin_public = _public_job_for_session(job, {"role": "admin", "permissions": ["*"]})
    assert "artifact_root" in admin_public
    assert "solver_root" in admin_public["result"]
