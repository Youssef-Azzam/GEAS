from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from implementation_root.scenario_factory.v3 import (
    EVConnectionRequest,
    PCCCandidate,
    ScenarioFactoryV3Config,
    assign_station_to_pcc,
    bisection_count_search,
    compute_operator_severity,
    sample_sessions,
    solve_ev_curtailment_proxy,
)
from implementation_root.scenario_factory.v3.ev_session_library import EVSession
from implementation_root.scenario_factory.v3.pf_runner import ACPFResult
from implementation_root.scenario_factory.v3.samplers import build_knob_table
from implementation_root.scenario_factory.v3.source_registry import (
    default_source_datasets,
    missing_required_sources,
    registry_frame,
)
from implementation_root.scenario_factory.v3.reports import render_source_registry_report
from implementation_root.scenario_factory.v3.upstream_network import (
    build_overhead_route_inventory,
    build_secondary_primary_rollup_constraints,
    build_upstream_network_evidence,
)


DOC_ROOT = Path("docs")

PUBLIC_DOCS = [
    "architecture/SYSTEM_ARCHITECTURE.md",
    "architecture/DESIGN_PATTERNS.md",
    "api/API_REFERENCE.md",
    "data/REMOTE_ARTIFACTS.md",
    "deployment/DOCKER_DEPLOYMENT.md",
    "limitations/TRUTH_BOUNDARIES.md",
    "model-cards/MODEL_CARD_INDEX.md",
]


def test_global_alpha_is_rejected() -> None:
    config = ScenarioFactoryV3Config(enable_global_alpha=True)
    with pytest.raises(ValueError, match="Global alpha"):
        config.validate()


def test_operator_severity_is_bounded() -> None:
    assert 0.0 <= compute_operator_severity(1.0, 1.0, 80.0) <= 100.0
    assert compute_operator_severity(0.2, 1.4, 21060.0) == 100.0
    assert compute_operator_severity(1.0, 1.0, 50.0, pf_converged=False) == 100.0


def test_pcc_assignment_rejects_mw_station_on_service_lateral() -> None:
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


def test_lhs_sampler_is_deterministic() -> None:
    left = build_knob_table(n=8, seed=42, method="lhs")
    right = build_knob_table(n=8, seed=42, method="lhs")
    assert left.equals(right)
    assert len(left) == 8


def test_sobol_or_fallback_sampler_is_deterministic() -> None:
    left = build_knob_table(n=8, seed=99, method="sobol")
    right = build_knob_table(n=8, seed=99, method="sobol")
    assert np.allclose(left.to_numpy(), right.to_numpy())


def test_boundary_search_uses_discrete_counts() -> None:
    seen: list[int] = []

    def evaluator(count: int) -> float:
        assert isinstance(count, int)
        seen.append(count)
        return count / 10.0

    result = bisection_count_search(0, 20, target_score=1.1, evaluator=evaluator, target_tier="near")
    assert result.selected_count is not None
    assert result.evaluated_counts == tuple(seen)
    assert all(isinstance(count, int) for count in result.evaluated_counts)


def test_opf_proxy_returns_deterministic_served_and_curtailed_energy() -> None:
    def evaluator(served_fraction: float) -> ACPFResult:
        if served_fraction <= 0.5:
            return ACPFResult(True, 0.99, 1.01, 80.0, 70.0)
        return ACPFResult(True, 0.70, 1.01, 700.0, 70.0)

    left = solve_ev_curtailment_proxy(100.0, evaluator, max_iterations=10)
    right = solve_ev_curtailment_proxy(100.0, evaluator, max_iterations=10)
    assert left.served_fraction == right.served_fraction
    assert left.served_ev_kwh == right.served_ev_kwh
    assert left.curtailed_ev_kwh == right.curtailed_ev_kwh
    assert left.served_ev_kwh + left.curtailed_ev_kwh == pytest.approx(100.0)
    assert left.post_control_feasible


def test_sample_sessions_is_deterministic() -> None:
    sessions = [
        EVSession(f"s{i}", "test", "public", i, 2, 7.0, 3.5, 7.4)
        for i in range(5)
    ]
    left = sample_sessions(sessions, 3, np.random.default_rng(7))
    right = sample_sessions(sessions, 3, np.random.default_rng(7))
    assert [session.session_id for session in left] == [session.session_id for session in right]


def test_source_registry_reports_missing_and_available_required_datasets(tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    grid_ev_data = tmp_path / "grid_ev_advisory" / "data"
    existing = project_root / "data" / "processed" / "os" / "london"
    existing.mkdir(parents=True)
    (existing / "uprn_london.parquet").write_bytes(b"placeholder")

    sources = default_source_datasets(project_root=project_root, grid_ev_data=grid_ev_data)
    frame = registry_frame(sources)
    missing = missing_required_sources(sources)
    assert frame["exists"].any()
    assert not missing.empty
    assert {"dataset_id", "role", "path", "exists", "v2_status"}.issubset(frame.columns)
    report = render_source_registry_report(frame)
    assert "Missing Required Sources" in report
    assert str(missing.iloc[0]["path"]) in report


def test_source_registry_covers_required_source_families_and_caveats() -> None:
    sources = default_source_datasets()
    frame = registry_frame(sources)
    ids = set(frame["dataset_id"])

    assert any(dataset_id.startswith("ukpn_") for dataset_id in ids)
    assert "simbench_mixed_all_0_sw" in ids
    assert "grid_ev_advisory_acn" in ids
    assert "grid_ev_advisory_dundee" in ids
    assert "grid_ev_advisory_optimise_prime" in ids
    assert "ukpn_overhead_lines_lv_hv_33_66_132kv" in ids
    assert "ukpn_primary_transformers" in ids
    assert "ukpn_ltds_true_peak_demand" in ids
    assert {"role", "authority_level", "caveat", "v2_status", "required_for_v3"}.issubset(frame.columns)
    assert frame["role"].map(bool).all()
    assert frame["authority_level"].map(bool).all()
    assert frame["caveat"].map(bool).all()
    assert set(frame["v2_status"]).issubset({"active", "not-active"})
    assert "not hidden UKPN LV cable truth" in "\n".join(frame["caveat"].astype(str))
    assert "Above-ground/overhead assets are real route evidence" in "\n".join(frame["caveat"].astype(str))


def test_upstream_network_distinguishes_overhead_from_underground_truth(tmp_path: Path) -> None:
    canonical = tmp_path / "canonical" / "ukpn"
    overhead_dir = canonical / "ukpn.network_infrastructure.ukpn_33kv_overhead_lines" / "snapshot=20260423T082255Z"
    overhead_dir.mkdir(parents=True)
    pd_frame = __import__("pandas").DataFrame(
        {
            "Geo Point": ["51.5, -0.1"],
            "Geo Shape": ['{"type":"LineString","coordinates":[[-0.1,51.5],[-0.2,51.6]]}'],
            "Voltage": ["33kV"],
        }
    )
    pd_frame.to_parquet(overhead_dir / "part-00000.parquet", index=False)

    inventory = build_overhead_route_inventory(canonical)
    observed = inventory[inventory["dataset_id"] == "ukpn_33kv_overhead_lines"].iloc[0]
    assert observed["observed_route_row_count"] == 1
    assert observed["bridge_evidence_level"] == "observed_overhead_route"
    assert bool(observed["usable_for_upstream_graph_context"]) is True
    assert bool(observed["usable_for_hidden_underground_lv_truth"]) is False


def test_upstream_rollup_constraints_keep_primary_mapping_honest() -> None:
    base_loads = __import__("pandas").DataFrame(
        {
            "secondary_area_id": ["area-a", "area-b"],
            "secondary_site_id": ["LPN-S1", "LPN-S2"],
            "base_peak_kw": [450.0, 550.0],
            "transformer_kva": [500.0, 500.0],
            "base_load_quality": ["ukpn_utilisation_calibrated", "measured"],
            "utilisation_band": ["80-100%", "100%+"],
            "utilisation_midpoint_pct": [90.0, 110.0],
        }
    )
    overhead = __import__("pandas").DataFrame(
        {
            "dataset_id": ["ukpn_33kv_overhead_lines"],
            "observed_route_row_count": [10],
        }
    )
    upstream = build_upstream_network_evidence(base_loads, overhead)
    assert upstream["overhead_route_context_available"].all()
    assert not upstream["underground_lv_truth_available"].any()
    assert set(upstream["primary_bridge_evidence_level"]) == {"unmapped_pending"}

    rollup = build_secondary_primary_rollup_constraints(upstream)
    assert "near_secondary_transformer_limit" in set(rollup["constraint_status"])
    assert "base_load_exceeds_transformer_rating" in set(rollup["constraint_status"])


def test_documentation_pack_exists_and_states_core_caveats() -> None:
    for doc in PUBLIC_DOCS:
        assert (DOC_ROOT / doc).exists(), doc
    combined_docs = "\n".join((DOC_ROOT / doc).read_text(encoding="utf-8") for doc in PUBLIC_DOCS)
    assert "modular monolith" in combined_docs.lower()
    assert "A surrogate model prediction is not exact physics." in combined_docs
    assert "EV-side RL recommends stations" in combined_docs
    assert "Heavy artifacts must be restored" in combined_docs
