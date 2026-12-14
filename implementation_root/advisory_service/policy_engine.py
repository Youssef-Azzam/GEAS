from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .reason_codes import (
    MODEL_MOCK_BLOCKS_CONFIDENT_OK,
    MODEL_NOT_ACCEPTED_BLOCKS_OK,
    PHYSICS_GATE_FAILED,
    PROVISIONAL_MODEL_BLOCKS_CONFIDENT_OK,
    SEVERE_OOD,
)
from .schemas import GateDecision, ProposalRequest, Verdict
from .surrogate_adapters import SurrogatePrediction


class PolicyDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Verdict
    reason_codes: list[str] = Field(default_factory=list)
    binding_constraints: list[str] = Field(default_factory=list)


class PolicyEngine:
    def decide(
        self,
        *,
        proposal: ProposalRequest,
        prediction: SurrogatePrediction,
        uq_gate: GateDecision | dict[str, Any],
        ood_gate: GateDecision | dict[str, Any],
        physics_gate: GateDecision | dict[str, Any],
    ) -> PolicyDecision:
        uq = _gate(uq_gate, "uq")
        ood = _gate(ood_gate, "ood")
        physics = _gate(physics_gate, "physics")
        reasons = [*uq.reason_codes, *ood.reason_codes, *physics.reason_codes]
        constraints: list[str] = []

        if physics.status == "fail":
            reasons.append(PHYSICS_GATE_FAILED)
            constraints.extend(_prediction_constraints(prediction))
            return PolicyDecision(verdict="REJECT", reason_codes=_unique(reasons), binding_constraints=constraints)
        if ood.status == "fail":
            reasons.append(SEVERE_OOD)
            return PolicyDecision(verdict="REJECT", reason_codes=_unique(reasons), binding_constraints=["training_support"])

        if prediction.model_status in {
            "candidate",
            "checkpoint_unaccepted",
            "unavailable",
            "missing",
            "checkpoint_failed",
            "static_screening_only",
        }:
            reasons.append(MODEL_NOT_ACCEPTED_BLOCKS_OK)
            return PolicyDecision(verdict="CAUTIOUS", reason_codes=_unique(reasons), binding_constraints=_prediction_constraints(prediction))
        if prediction.model_status == "mock":
            reasons.append(MODEL_MOCK_BLOCKS_CONFIDENT_OK)
            return PolicyDecision(verdict="CAUTIOUS", reason_codes=_unique(reasons), binding_constraints=_prediction_constraints(prediction))
        if prediction.model_status == "checkpoint_provisional":
            reasons.append(PROVISIONAL_MODEL_BLOCKS_CONFIDENT_OK)
            return PolicyDecision(verdict="CAUTIOUS", reason_codes=_unique(reasons), binding_constraints=_prediction_constraints(prediction))
        if uq.status in {"warn", "fail"} or ood.status == "warn":
            return PolicyDecision(verdict="CAUTIOUS", reason_codes=_unique(reasons), binding_constraints=_prediction_constraints(prediction))

        if prediction.model_status not in {"accepted", "checkpoint_accepted", "checkpoint_approved"}:
            reasons.append(MODEL_NOT_ACCEPTED_BLOCKS_OK)
            return PolicyDecision(verdict="CAUTIOUS", reason_codes=_unique(reasons), binding_constraints=_prediction_constraints(prediction))

        return PolicyDecision(verdict="OK", reason_codes=_unique(reasons or ["policy_all_gates_passed"]), binding_constraints=[])


def _gate(value: GateDecision | dict[str, Any], name: str) -> GateDecision:
    if isinstance(value, GateDecision):
        return value
    return GateDecision(name=str(value.get("name") or name), status=value["status"], reason_codes=list(value.get("reason_codes") or []))


def _prediction_constraints(prediction: SurrogatePrediction) -> list[str]:
    constraints: list[str] = []
    v_min = [value for value in prediction.predictions.v_min_pu if value is not None]
    edge_loading = [value for value in prediction.predictions.worst_edge_loading_percent if value is not None]
    trafo_loading = [value for value in prediction.predictions.worst_trafo_loading_percent if value is not None]
    if v_min and min(v_min) < 0.955:
        constraints.append("voltage_lower_bound")
    if edge_loading and max(edge_loading) > 88.0:
        constraints.append("edge_thermal_limit")
    if trafo_loading and max(trafo_loading) > 88.0:
        constraints.append("transformer_thermal_limit")
    if not constraints:
        constraints.append("model_confidence")
    return constraints


def _unique(values: list[str]) -> list[str]:
    out: list[str] = []
    for value in values:
        if value and value not in out:
            out.append(value)
    return out
