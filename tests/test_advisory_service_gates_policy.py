from __future__ import annotations

from implementation_root.advisory_service.demo_fixtures import demo_proposal
from implementation_root.advisory_service.feature_builder import FeatureBuilder
from implementation_root.advisory_service.physics_gate import PhysicsGate
from implementation_root.advisory_service.policy_engine import PolicyEngine
from implementation_root.advisory_service.schemas import PredictionSeries
from implementation_root.advisory_service.snapshot_store import SnapshotStore
from implementation_root.advisory_service.surrogate_adapters import SurrogatePrediction
from implementation_root.advisory_service.uq_ood import OODGate


def _prediction(**overrides):
    series = PredictionSeries(
        v_min_pu=overrides.pop("v_min_pu", [0.98] * 48),
        v_max_pu=overrides.pop("v_max_pu", [1.02] * 48),
        worst_edge_loading_percent=overrides.pop("worst_edge_loading_percent", [55.0] * 48),
        worst_trafo_loading_percent=overrides.pop("worst_trafo_loading_percent", [52.0] * 48),
        stress_score=overrides.pop("stress_score", [0.25] * 48),
    )
    return SurrogatePrediction(
        predictions=series,
        model_id="accepted-fixture",
        model_status=overrides.pop("model_status", "accepted"),
        uncertainty_width=overrides.pop("uncertainty_width", 0.01),
        diagnostics=overrides,
    )


def test_voltage_violation_returns_reject() -> None:
    prediction = _prediction(v_min_pu=[0.93] * 48)
    physics = PhysicsGate().evaluate(prediction.predictions)
    decision = PolicyEngine().decide(
        proposal=demo_proposal(),
        prediction=prediction,
        uq_gate={"status": "pass", "reason_codes": []},
        ood_gate={"status": "pass", "reason_codes": []},
        physics_gate=physics.model_dump(),
    )

    assert decision.verdict == "REJECT"
    assert "physics_gate_failed" in decision.reason_codes


def test_overvoltage_and_incomplete_prediction_fail_physics_gate() -> None:
    overvoltage = PhysicsGate().evaluate(_prediction(v_max_pu=[1.20] * 48).predictions)
    incomplete = PhysicsGate().evaluate(_prediction(v_min_pu=[0.98, *([None] * 47)]).predictions)

    assert overvoltage.status == "fail"
    assert "predicted_voltage_violation" in overvoltage.reason_codes
    assert incomplete.status == "fail"
    assert "unavailable_prediction" in incomplete.reason_codes


def test_missing_training_support_fails_ood_gate() -> None:
    proposal = demo_proposal()
    snapshot = SnapshotStore.demo().load(proposal.snapshot_id, proposal.area_id)
    bundle = FeatureBuilder().build(snapshot, proposal)
    unsupported = snapshot.model_copy(update={"training_support": {}})

    gate = OODGate().evaluate(proposal, unsupported, bundle)

    assert gate.status == "fail"
    assert "missing_training_support" in gate.reason_codes


def test_high_uncertainty_blocks_ok() -> None:
    prediction = _prediction(uncertainty_width=0.08)
    decision = PolicyEngine().decide(
        proposal=demo_proposal(),
        prediction=prediction,
        uq_gate={"status": "warn", "reason_codes": ["high_uncertainty"]},
        ood_gate={"status": "pass", "reason_codes": []},
        physics_gate={"status": "pass", "reason_codes": []},
    )

    assert decision.verdict == "CAUTIOUS"
    assert "high_uncertainty" in decision.reason_codes


def test_severe_ood_blocks_ok() -> None:
    prediction = _prediction()
    decision = PolicyEngine().decide(
        proposal=demo_proposal(),
        prediction=prediction,
        uq_gate={"status": "pass", "reason_codes": []},
        ood_gate={"status": "fail", "reason_codes": ["severe_ood"]},
        physics_gate={"status": "pass", "reason_codes": []},
    )

    assert decision.verdict == "REJECT"
    assert "severe_ood" in decision.reason_codes


def test_policy_engine_is_final_verdict_source() -> None:
    prediction = _prediction()

    assert not hasattr(prediction, "verdict")
    assert PolicyEngine().decide(
        proposal=demo_proposal(),
        prediction=prediction,
        uq_gate={"status": "pass", "reason_codes": []},
        ood_gate={"status": "pass", "reason_codes": []},
        physics_gate={"status": "pass", "reason_codes": []},
    ).verdict == "OK"


def test_provisional_checkpoint_never_independently_returns_ok() -> None:
    prediction = _prediction(model_status="checkpoint_provisional")

    decision = PolicyEngine().decide(
        proposal=demo_proposal(),
        prediction=prediction,
        uq_gate={"status": "pass", "reason_codes": []},
        ood_gate={"status": "pass", "reason_codes": []},
        physics_gate={"status": "pass", "reason_codes": []},
    )

    assert decision.verdict == "CAUTIOUS"
    assert "provisional_model_blocks_confident_ok" in decision.reason_codes
