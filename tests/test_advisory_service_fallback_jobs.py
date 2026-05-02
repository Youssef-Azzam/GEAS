from __future__ import annotations

from pathlib import Path

from implementation_root.advisory_service.config import AdvisorySettings
from implementation_root.advisory_service.demo_fixtures import demo_proposal
from implementation_root.advisory_service.fallback_jobs import FallbackJobCoordinator
from implementation_root.advisory_service.persistence.repositories import PersistentAdvisoryStore
from implementation_root.advisory_service.schemas import (
    CounterOfferPayload,
    FallbackAdvisoryResult,
    GateDecision,
)
from implementation_root.advisory_service.service import AdvisoryService


class _Gate:
    def __init__(self, name: str, status: str, reason: str | None = None) -> None:
        self.name = name
        self.status = status
        self.reason = reason

    def evaluate(self, *_args, **_kwargs) -> GateDecision:
        return GateDecision(
            name=self.name,
            status=self.status,
            reason_codes=[] if self.reason is None else [self.reason],
        )


class _Fallback:
    def __init__(self, result: FallbackAdvisoryResult) -> None:
        self.result = result
        self.calls = 0

    def evaluate(self, _proposal):
        self.calls += 1
        return self.result


def _counter_offer() -> CounterOfferPayload:
    return CounterOfferPayload(
        recommended_max_ev_kw_by_time=[10.0] * 48,
        original_kwh=240.0,
        served_kwh=240.0,
        deferred_kwh=0.0,
        curtailed_kwh=0.0,
        served_fraction=1.0,
        energy_conservation_passed=True,
        gate_agreement=True,
        requires_reevaluation=False,
        counter_offer_status="opf_proxy",
    )


def _validated_exact_result(proposal_id: str) -> FallbackAdvisoryResult:
    return FallbackAdvisoryResult(
        status="complete",
        evidence_kind="opf_ac_pf_exact_proposal",
        proposal_id=proposal_id,
        scenario_id="scenario-safe",
        exact_proposal_match=True,
        feasible=True,
        allowed_kw=10.0,
        counter_offer=_counter_offer(),
        voltage_min_pu=0.98,
        max_line_loading_percent=70.0,
        max_trafo_loading_percent=72.0,
        voltage_series=[0.98] * 48,
        line_loading_series=[70.0] * 48,
        trafo_loading_series=[72.0] * 48,
        solver_status="solved",
        ac_pf_validation_status="passed",
        all48_complete=True,
        energy_conservation_passed=True,
        input_hash="sha256:input",
        artifact_hash="sha256:artifact",
        manifest_hash="sha256:manifest",
        reason_codes=["exact_validated_opf_proposal"],
        message="Exact proposal-hash OPF/AC-PF result.",
    )


def test_fallback_job_submission_is_deduplicated_by_canonical_proposal_hash(tmp_path: Path) -> None:
    enqueued: list[str] = []
    settings = AdvisorySettings(
        fallback_queue_enabled=True,
        queue_backend="rq",
        fallback_output_root=tmp_path,
    )
    coordinator = FallbackJobCoordinator(
        settings=settings,
        enqueue_func=lambda job_id, _proposal: enqueued.append(job_id),
    )
    proposal = demo_proposal("safe")

    first = coordinator.submit(proposal, parent_audit_id="audit-parent")
    second = coordinator.submit(proposal, parent_audit_id="audit-parent")

    assert first.job_id == second.job_id
    assert first.proposal_hash == second.proposal_hash
    assert first.deduplicated is False
    assert second.deduplicated is True
    assert enqueued == [first.job_id]


def test_fallback_job_survives_coordinator_and_sqlite_restart(tmp_path: Path) -> None:
    database_url = f"sqlite:///{(tmp_path / 'advisory.db').as_posix()}"
    settings = AdvisorySettings(
        database_url=database_url,
        fallback_queue_enabled=True,
        fallback_output_root=tmp_path / "jobs",
    )
    first_store = PersistentAdvisoryStore(database_url)
    first = FallbackJobCoordinator(
        settings=settings,
        persistence=first_store,
        enqueue_func=lambda *_args: None,
    ).submit(demo_proposal("safe"), parent_audit_id="audit-parent")

    restarted = FallbackJobCoordinator(
        settings=settings,
        persistence=PersistentAdvisoryStore(database_url),
        enqueue_func=lambda *_args: None,
    )
    restored = restarted.get(first.job_id)

    assert restored is not None
    assert restored.job_id == first.job_id
    assert restored.proposal_hash == first.proposal_hash
    assert restored.parent_audit_id == "audit-parent"
    by_hash = restarted.find_by_hash(first.proposal_hash)
    assert by_hash is not None
    assert by_hash.job_id == first.job_id


def test_scenario_summary_evidence_never_becomes_station_level_physics_decision() -> None:
    proposal = demo_proposal("safe").model_copy(update={"metadata": {"scenario_id": "scenario-safe"}})
    summary = FallbackAdvisoryResult(
        status="available",
        evidence_kind="opf_ac_pf_scenario_summary",
        proposal_id=proposal.proposal_id,
        scenario_id="scenario-safe",
        exact_proposal_match=False,
        feasible=True,
        allowed_kw=None,
        reason_codes=["exact_validated_opf_scenario_evidence"],
        message="Scenario evidence only.",
    )
    service = AdvisoryService()
    service.ood_gate = _Gate("ood", "fail", "severe_ood")
    service.fallback_engine = _Fallback(summary)

    response = service.evaluate(proposal)

    assert response.verdict == "REJECT"
    assert response.execution.decision_source == "policy"
    assert response.execution.fallback_status == "unavailable"
    assert response.fallback is None or response.fallback.evidence_kind == "opf_ac_pf_scenario_summary"
    assert response.counter_offer.counter_offer_status == "unavailable"


def test_exact_all48_ac_pf_result_may_return_ok() -> None:
    proposal = demo_proposal("safe").model_copy(update={"metadata": {"scenario_id": "scenario-safe"}})
    service = AdvisoryService()
    service.ood_gate = _Gate("ood", "fail", "severe_ood")
    service.fallback_engine = _Fallback(_validated_exact_result(proposal.proposal_id))

    response = service.evaluate(proposal)

    assert response.verdict == "OK"
    assert response.model_status == "physics_fallback"
    assert response.execution.decision_source == "physics_fallback"
    assert response.execution.fallback_status == "complete"
    assert response.fallback is not None
    assert response.fallback.exact_proposal_match is True
    assert response.counter_offer.counter_offer_status == "opf_proxy"


def test_uncertainty_only_escalation_queues_cautious_but_physics_failure_queues_reject(tmp_path: Path) -> None:
    proposal = demo_proposal("safe").model_copy(update={"metadata": {"scenario_id": "scenario-safe"}})
    settings = AdvisorySettings(fallback_queue_enabled=True, fallback_output_root=tmp_path)
    coordinator = FallbackJobCoordinator(settings=settings, enqueue_func=lambda *_args: None)
    unavailable = FallbackAdvisoryResult(
        status="unavailable",
        evidence_kind="opf_ac_pf_scenario_summary",
        proposal_id=proposal.proposal_id,
        exact_proposal_match=False,
        reason_codes=["opf_evidence_not_mapped"],
        message="No cached exact result.",
    )

    uncertainty_service = AdvisoryService(settings=settings, fallback_job_coordinator=coordinator)
    uncertainty_service.uq_gate = _Gate("uq", "fail", "high_uncertainty")
    uncertainty_service.ood_gate = _Gate("ood", "pass")
    uncertainty_service.physics_gate = _Gate("physics", "pass")
    uncertainty_service.fallback_engine = _Fallback(unavailable)
    cautious = uncertainty_service.evaluate(proposal)

    assert cautious.verdict == "CAUTIOUS"
    assert cautious.execution.fallback_status == "queued"
    assert cautious.fallback is not None and cautious.fallback.job_id

    physics_settings = AdvisorySettings(fallback_queue_enabled=True, fallback_output_root=tmp_path / "physics")
    physics_coordinator = FallbackJobCoordinator(settings=physics_settings, enqueue_func=lambda *_args: None)
    physics_service = AdvisoryService(settings=physics_settings, fallback_job_coordinator=physics_coordinator)
    physics_service.uq_gate = _Gate("uq", "pass")
    physics_service.ood_gate = _Gate("ood", "pass")
    physics_service.physics_gate = _Gate("physics", "fail", "predicted_thermal_violation")
    physics_service.fallback_engine = _Fallback(unavailable)
    rejected = physics_service.evaluate(proposal.model_copy(update={"proposal_id": "proposal-physics"}))

    assert rejected.verdict == "REJECT"
    assert rejected.execution.fallback_status == "queued"


def test_gate_passing_request_does_not_enqueue_fallback(tmp_path: Path) -> None:
    enqueued: list[str] = []
    settings = AdvisorySettings(fallback_queue_enabled=True, fallback_output_root=tmp_path)
    coordinator = FallbackJobCoordinator(
        settings=settings,
        enqueue_func=lambda job_id, _proposal: enqueued.append(job_id),
    )
    service = AdvisoryService(settings=settings, fallback_job_coordinator=coordinator)
    service.uq_gate = _Gate("uq", "pass")
    service.ood_gate = _Gate("ood", "pass")
    service.physics_gate = _Gate("physics", "pass")

    service.evaluate(demo_proposal("safe"))

    assert enqueued == []
