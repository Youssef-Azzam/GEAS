import json
from collections import defaultdict
from pathlib import Path


LAKE_ROOT = Path("implementation_root/dashboard/phase39_rehearsal_1000")


def _read_json(relative_path):
    path = LAKE_ROOT / relative_path
    assert path.exists(), f"Missing dashboard lake file: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest():
    return _read_json("manifest.json")


def _area_index():
    return _read_json("area_index.json")


def _candidate_index():
    return _read_json("candidate_index.json")


def _scenario_index():
    return _read_json("scenario_index.json")


def _first_existing_path(rows, key):
    for row in rows:
        value = row.get(key)
        if value and (LAKE_ROOT / value).exists():
            return value
    raise AssertionError(f"No row has an existing {key}")


def test_lazy_loader_startup_contract_does_not_load_full_dataset():
    manifest = _manifest()

    assert manifest["lazy_loading_policy"]["loads_full_dataset_at_startup"] is False
    assert manifest["startup_files"] == ["manifest.json", "area_index.json"]
    assert manifest["area_count"] == 1000
    assert manifest["scenario_count"] == 1616
    assert "candidate_index.json" not in manifest["startup_files"]
    assert "scenario_index.json" not in manifest["startup_files"]
    assert "timestep_index.json" not in manifest["startup_files"]


def test_selected_candidate_changes_topology_payload():
    candidates = [
        row for row in _candidate_index()
        if row.get("production_selectable") and row.get("topology_path")
    ]
    assert len(candidates) >= 2

    first = _read_json(candidates[0]["topology_path"])
    second = _read_json(candidates[1]["topology_path"])

    assert first["candidate"]["topology_candidate_id"] != second["candidate"]["topology_candidate_id"]
    assert first["candidate"]["candidate_type"]
    assert second["candidate"]["candidate_type"]
    first_node_ids = {node.get("electrical_node_id") for node in first["nodes"]}
    second_node_ids = {node.get("electrical_node_id") for node in second["nodes"]}
    assert first_node_ids != second_node_ids


def test_selected_scenario_changes_time_series_and_public_ev_ordering():
    by_candidate = defaultdict(dict)
    for scenario in _scenario_index():
        family = scenario.get("scenario_family")
        if family in {"public_ev_pressure_low", "public_ev_pressure_medium"}:
            by_candidate[scenario.get("topology_candidate_id")][family] = scenario

    pair = next(
        families for families in by_candidate.values()
        if {"public_ev_pressure_low", "public_ev_pressure_medium"}.issubset(families)
    )
    low = _read_json(pair["public_ev_pressure_low"]["scenario_summary_path"])
    medium = _read_json(pair["public_ev_pressure_medium"]["scenario_summary_path"])

    def public_ev_total(payload):
        return sum(
            point.get("public_ev_kw") or 0.0
            for point in payload["scenario_global"]["global_total_injection_series"]
        )

    assert low["metadata"]["scenario_family"] == "public_ev_pressure_low"
    assert medium["metadata"]["scenario_family"] == "public_ev_pressure_medium"
    assert public_ev_total(medium) > public_ev_total(low) > 0.0


def test_selected_timestep_chunk_changes_map_colouring_contract():
    scenario_path = _first_existing_path(_scenario_index(), "timestep_index_path")
    timestep_index = _read_json(scenario_path)
    assert timestep_index

    chunk = _read_json(timestep_index[0]["path"])
    assert chunk["step_start"] <= chunk["step_end"]

    buses = chunk.get("bus_step_results", [])
    lines = chunk.get("line_step_results", [])
    trafos = chunk.get("trafo_step_results", [])
    solver_steps = chunk.get("solver_steps", [])
    assert solver_steps
    assert all("solver_status" in step and "label_valid" in step for step in solver_steps)
    assert any("voltage_status" in row for row in buses)
    assert any("loading_status" in row for row in lines + trafos)
    assert any("is_critical_element" in row for row in lines + trafos)


def test_missing_selected_asset_data_is_unavailable_not_zero_filled():
    base_scenario = next(
        row for row in _scenario_index()
        if row.get("scenario_family") == "base_no_ev"
    )
    payload = _read_json(base_scenario["scenario_summary_path"])
    selected_asset = payload["selected_asset"]

    assert selected_asset["active_in_selected_scenario"] is False
    assert selected_asset["no_data_reason"] in {
        "not active in selected scenario",
        "not applicable",
        "unavailable",
        "blocked by scope",
    }
    assert selected_asset["current_p_kw"] is None
    assert selected_asset["peak_p_kw"] is None
    assert selected_asset["p_kw_series"] == []


def test_global_metrics_are_not_exposed_as_selected_local_metrics():
    scenario_path = _first_existing_path(_scenario_index(), "scenario_summary_path")
    payload = _read_json(scenario_path)

    local_scope = payload["selected_local_network"]
    global_scope = payload["scenario_global"]

    assert "global_headroom_series" not in local_scope
    assert "global_worst_loading_series" not in local_scope
    assert "incident_line_loading_series" not in global_scope
    assert local_scope.get("no_data_reason") or local_scope.get("incident_line_loading_series") is not None


def test_identity_fields_and_screening_caveats_are_preserved():
    scenario_path = _first_existing_path(_scenario_index(), "scenario_summary_path")
    payload = _read_json(scenario_path)
    metadata = payload["metadata"]

    assert metadata["topology_candidate_id"]
    assert metadata["candidate_type"]
    assert metadata["secondary_area_id"]
    assert metadata["scenario_family"]
    assert metadata["screening_label_not_operational_approval"] is True
    assert "Screening label, not operational approval." in metadata["caveats"]
    assert "not exact hidden UKPN LV cable truth" in metadata["caveats"]


def test_qa_fail_candidates_not_selectable_as_production():
    candidates = _candidate_index()
    production_rows = [row for row in candidates if row.get("production_selectable")]
    assert production_rows
    assert all(row.get("qa_pass") is True for row in production_rows)
    assert all(row.get("lane") == "production" for row in production_rows)


def test_reinforcement_candidates_are_stress_mode_only():
    candidates = _candidate_index()
    stress_rows = [
        row for row in candidates
        if row.get("stress_only") or row.get("reinforcement_only") or row.get("lane") == "stress_reinforcement"
    ]
    assert stress_rows
    assert all(row.get("production_selectable") is False for row in stress_rows)
    assert all(row.get("production_label_allowed") is False for row in stress_rows)
    assert all(row.get("lane") == "stress_reinforcement" for row in stress_rows)


def test_dashboard_readiness_report_is_internal_review_ready():
    report = _read_json("dashboard_readiness_report.json")

    assert report["verdict"] == "DASHBOARD_TOPOLOGY_READY_FOR_INTERNAL_REVIEW"
    assert all(check["passed"] for check in report["checks"])
