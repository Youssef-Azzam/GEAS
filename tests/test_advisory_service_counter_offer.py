from __future__ import annotations

from implementation_root.advisory_service.counter_offer import CounterOfferEngine
from implementation_root.advisory_service.demo_fixtures import DEMO_AREA_ID, DEMO_SNAPSHOT_ID, demo_proposal
from implementation_root.advisory_service.feature_builder import FeatureBuilder
from implementation_root.advisory_service.policy_engine import PolicyDecision
from implementation_root.advisory_service.snapshot_store import SnapshotStore
from implementation_root.advisory_service.surrogate_adapters import MockSurrogateAdapter


def test_rejected_high_peak_proposal_gets_actionable_constraints() -> None:
    proposal = demo_proposal("reject")
    snapshot = SnapshotStore.demo().load(DEMO_SNAPSHOT_ID, DEMO_AREA_ID)
    bundle = FeatureBuilder().build(snapshot, proposal)
    prediction = MockSurrogateAdapter().predict(proposal, snapshot, bundle)
    decision = PolicyDecision(verdict="REJECT", reason_codes=["predicted_thermal_violation"], binding_constraints=[])

    offer = CounterOfferEngine().build(proposal, prediction.predictions, decision)

    assert offer.counter_offer_status == "rule_based"
    assert min(offer.recommended_max_ev_kw_by_time) < max(step.ev_kw for step in proposal.submitted_schedule)
    assert offer.binding_constraints


def test_energy_conserving_shift_preserves_total_kwh_when_capacity_exists() -> None:
    proposal = demo_proposal("cautious")
    snapshot = SnapshotStore.demo().load(DEMO_SNAPSHOT_ID, DEMO_AREA_ID)
    bundle = FeatureBuilder().build(snapshot, proposal)
    prediction = MockSurrogateAdapter().predict(proposal, snapshot, bundle)
    decision = PolicyDecision(verdict="CAUTIOUS", reason_codes=["near_limit"], binding_constraints=[])

    offer = CounterOfferEngine().build(proposal, prediction.predictions, decision)

    assert offer.energy_conservation_passed is True
    assert offer.curtailed_kwh == 0
    assert offer.served_kwh + offer.deferred_kwh == offer.original_kwh
