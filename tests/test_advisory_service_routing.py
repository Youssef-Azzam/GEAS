from __future__ import annotations

from implementation_root.advisory_service.demo_fixtures import demo_proposal
from implementation_root.advisory_service.schemas import FallbackAdvisoryResult, GateDecision
from implementation_root.advisory_service.service import AdvisoryService


class _FailGate:
    def __init__(self, name: str, reason: str) -> None:
        self.name = name
        self.reason = reason

    def evaluate(self, *_args, **_kwargs) -> GateDecision:
        return GateDecision(name=self.name, status="fail", reason_codes=[self.reason])


class _Fallback:
    def __init__(self, available: bool) -> None:
        self.available = available
        self.calls = 0

    def evaluate(self, proposal):
        self.calls += 1
        if self.available:
            return FallbackAdvisoryResult(
                status="available",
                evidence_kind="opf_ac_pf_scenario_summary",
                proposal_id=proposal.proposal_id,
                scenario_id=str(proposal.metadata.get("scenario_id") or "") or None,
                feasible=True,
                voltage_min_pu=0.97,
                max_line_loading_percent=72.0,
                max_trafo_loading_percent=75.0,
                reason_codes=["exact_validated_opf_scenario_evidence"],
                message="Exact scenario-level fallback evidence.",
            )
        return FallbackAdvisoryResult(
            status="unavailable",
            evidence_kind="opf_ac_pf_scenario_summary",
            proposal_id=proposal.proposal_id,
            feasible=None,
            reason_codes=["opf_evidence_not_mapped"],
            message="No fallback evidence.",
        )


def test_ood_failure_does_not_promote_scenario_summary_to_station_fallback() -> None:
    service = AdvisoryService()
    fallback = _Fallback(available=True)
    service.ood_gate = _FailGate("ood", "severe_ood")
    service.fallback_engine = fallback

    response = service.evaluate(demo_proposal("safe").model_copy(update={"metadata": {"scenario_id": "scenario-safe"}}))

    assert fallback.calls == 1
    assert response.verdict == "REJECT"
    assert response.execution.decision_source == "policy"
    assert response.execution.fallback_status == "unavailable"
    assert response.provenance.source_kind != "physics_fallback"
    assert response.fallback is not None
    assert response.fallback.evidence_kind == "opf_ac_pf_scenario_summary"
    assert response.fallback.exact_proposal_match is False


def test_failed_gate_without_fallback_returns_explicit_safe_rejection() -> None:
    service = AdvisoryService()
    fallback = _Fallback(available=False)
    service.uq_gate = _FailGate("uq", "high_uncertainty")
    service.fallback_engine = fallback

    response = service.evaluate(demo_proposal("safe").model_copy(update={"metadata": {"scenario_id": "scenario-safe"}}))

    assert fallback.calls == 1
    assert response.verdict == "REJECT"
    assert response.execution.decision_source == "policy"
    assert response.execution.fallback_status == "unavailable"
    assert "physics_fallback_unavailable" in response.reason_codes


def test_fixture_request_remains_visibly_fixture() -> None:
    service = AdvisoryService()
    proposal = demo_proposal("safe").model_copy(
        update={"metadata": {"source_fixture": "saved-ok", "scenario_id": "fixture-scenario"}}
    )

    response = service.evaluate(proposal)

    assert response.model_status == "fixture"
    assert response.execution.fixture_status == "fixture"
    assert response.execution.decision_source == "fixture"
    assert response.provenance.source_kind == "fixture"
