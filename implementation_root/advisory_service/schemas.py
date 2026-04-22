from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


HORIZON_STEPS = 48
SCHEMA_VERSION = "grid_ev_advisory.v1"

Verdict = Literal["OK", "CAUTIOUS", "REJECT"]
GateStatus = Literal["pass", "warn", "fail"]
ModelStatus = Literal[
    "mock",
    "candidate",
    "checkpoint_provisional",
    "checkpoint_approved",
    "physics_fallback",
    "fixture",
    "accepted",
    "checkpoint_accepted",
    "checkpoint_unaccepted",
    "checkpoint_failed",
    "static_screening_only",
    "missing",
    "unavailable",
]
PromotionStatus = Literal["mock", "candidate", "provisional", "approved", "failed", "fallback", "fixture"]
FallbackStatus = Literal[
    "not_attempted",
    "available",
    "unavailable",
    "used",
    "queued",
    "running",
    "complete",
    "failed",
    "cancelled",
]
FixtureStatus = Literal["live", "fixture"]
CounterOfferStatus = Literal["not_needed", "rule_based", "opf_proxy", "opf_shift_label_backed", "unavailable"]
FallbackJobState = Literal["queued", "running", "complete", "failed", "cancelled"]
JobState = Literal[
    "RECEIVED",
    "VALIDATING",
    "SNAPSHOT_LOADING",
    "FEATURE_BUILDING",
    "INFERENCING",
    "GATING",
    "COUNTER_OFFERING",
    "AUDITING",
    "BUILDING_FEATURES",
    "RUNNING_MODEL",
    "RUNNING_GATES",
    "BUILDING_COUNTER_OFFER",
    "COMPLETE",
    "FAILED",
    "CANCELLED",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _validate_horizon(value: list[Any]) -> list[Any]:
    if len(value) != HORIZON_STEPS:
        raise ValueError(f"expected exactly {HORIZON_STEPS} values")
    return value


class ScheduleStep(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    step: int = Field(ge=0, lt=HORIZON_STEPS)
    ev_kw: float = Field(ge=0.0, allow_inf_nan=False)
    station_id: str | None = None
    node_id: str | None = None


class ProposalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: str = SCHEMA_VERSION
    proposal_id: str
    client_id: str = "demo-client"
    area_id: str
    snapshot_id: str
    timebase_minutes: int = Field(default=30, ge=1)
    horizon_steps: int = HORIZON_STEPS
    submitted_schedule: list[ScheduleStep]
    requested_energy_kwh: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_contract(self) -> "ProposalRequest":
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {self.schema_version!r}")
        if self.horizon_steps != HORIZON_STEPS:
            raise ValueError(f"horizon_steps must be {HORIZON_STEPS}")
        if len(self.submitted_schedule) != HORIZON_STEPS:
            raise ValueError(f"submitted_schedule must contain {HORIZON_STEPS} steps")
        steps = [item.step for item in self.submitted_schedule]
        if sorted(steps) != list(range(HORIZON_STEPS)):
            raise ValueError("submitted_schedule steps must be exactly 0..47")
        if self.requested_energy_kwh == 0.0:
            self.requested_energy_kwh = round(
                sum(item.ev_kw for item in self.submitted_schedule) * self.timebase_minutes / 60.0,
                6,
            )
        return self


class EvCompanyScheduleRequest(BaseModel):
    """Presentation-facing intake contract for an EV-company schedule.

    The external caller sends one 48-step station schedule plus the exact
    DigitalTwin snapshot context. The runtime converts it to the canonical
    ProposalRequest so all existing UQ/OOD, physics, persistence, and fallback
    behavior remains unchanged.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: Literal["grid_ev_company_schedule.v1"] = "grid_ev_company_schedule.v1"
    request_id: str
    client_id: str
    area_id: str
    scenario_id: str
    station_id: str
    snapshot_id: str
    schedule_kw: list[float]
    timebase_minutes: int = Field(default=30, ge=1)
    node_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("schedule_kw")
    @classmethod
    def validate_schedule_kw(cls, value: list[float]) -> list[float]:
        if len(value) != HORIZON_STEPS:
            raise ValueError(f"schedule_kw must contain {HORIZON_STEPS} values")
        if any(not math.isfinite(float(item)) for item in value):
            raise ValueError("schedule_kw must contain only finite values")
        if any(item < 0 for item in value):
            raise ValueError("schedule_kw cannot contain negative values")
        return value

    def to_proposal(self) -> ProposalRequest:
        schedule = [
            ScheduleStep(
                step=step,
                ev_kw=float(ev_kw),
                station_id=self.station_id,
                node_id=self.node_id,
            )
            for step, ev_kw in enumerate(self.schedule_kw)
        ]
        return ProposalRequest(
            proposal_id=f"ev-company-{self.request_id}",
            client_id=self.client_id,
            area_id=self.area_id,
            snapshot_id=self.snapshot_id,
            timebase_minutes=self.timebase_minutes,
            submitted_schedule=schedule,
            metadata={
                **self.metadata,
                "intake_contract": self.schema_version,
                "external_request_id": self.request_id,
                "scenario_id": self.scenario_id,
                "station_id": self.station_id,
                "source": "ev_company_schedule_api",
            },
        )


class PredictionSeries(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    v_min_pu: list[float | None]
    v_max_pu: list[float | None]
    worst_edge_loading_percent: list[float | None]
    worst_trafo_loading_percent: list[float | None]
    stress_score: list[float | None]
    binding_node_ids_by_time: list[list[str]] = Field(default_factory=lambda: [[] for _ in range(HORIZON_STEPS)])
    binding_edge_ids_by_time: list[list[str]] = Field(default_factory=lambda: [[] for _ in range(HORIZON_STEPS)])

    @field_validator(
        "v_min_pu",
        "v_max_pu",
        "worst_edge_loading_percent",
        "worst_trafo_loading_percent",
        "stress_score",
    )
    @classmethod
    def validate_numeric_prediction_series(cls, value: list[Any]) -> list[Any]:
        _validate_horizon(value)
        if any(item is not None and not math.isfinite(float(item)) for item in value):
            raise ValueError("prediction series must contain only finite values or null")
        return value

    @field_validator("binding_node_ids_by_time", "binding_edge_ids_by_time")
    @classmethod
    def validate_binding_identifier_series(cls, value: list[list[str]]) -> list[list[str]]:
        _validate_horizon(value)
        if any(not isinstance(item, list) for item in value):
            raise ValueError("binding identifier series must contain one list per timestep")
        return value


class GateDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    status: GateStatus
    reason_codes: list[str] = Field(default_factory=list)
    score: float | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class GatesPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uq: GateDecision
    ood: GateDecision
    physics: GateDecision
    policy: GateDecision


class ShiftSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    from_step: int = Field(ge=0, lt=HORIZON_STEPS)
    to_step: int = Field(ge=0, lt=HORIZON_STEPS)
    shifted_kw: float = Field(ge=0.0)
    shifted_kwh: float = Field(ge=0.0)
    reason_codes: list[str] = Field(default_factory=list)


class CounterOfferPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recommended_max_ev_kw_by_time: list[float]
    shift_suggestions: list[ShiftSuggestion] = Field(default_factory=list)
    original_kwh: float = Field(ge=0.0)
    served_kwh: float = Field(ge=0.0)
    deferred_kwh: float = Field(ge=0.0)
    curtailed_kwh: float = Field(ge=0.0)
    served_fraction: float = Field(ge=0.0, le=1.0)
    binding_constraints: list[str] = Field(default_factory=list)
    energy_conservation_passed: bool
    gate_agreement: bool
    requires_reevaluation: bool = False
    counter_offer_status: CounterOfferStatus
    reason_codes: list[str] = Field(default_factory=list)

    @field_validator("recommended_max_ev_kw_by_time")
    @classmethod
    def validate_cap_horizon(cls, value: list[float]) -> list[float]:
        _validate_horizon(value)
        if any(not math.isfinite(float(item)) for item in value):
            raise ValueError("recommended caps must contain only finite values")
        return value


class ProvenancePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    model_id: str
    model_status: ModelStatus
    data_manifest_id: str
    feature_schema_hash: str
    snapshot_id: str
    adapter_kind: str
    source_kind: Literal["mock", "surrogate", "physics_fallback", "fixture"] = "mock"
    calibration_version: str = "none"
    model_source: str = "mock"
    decision_source: Literal["policy", "physics_fallback", "fixture"] = "policy"
    promotion_status: PromotionStatus = "mock"
    fallback_status: FallbackStatus = "not_attempted"
    fixture_status: FixtureStatus = "live"
    limitations: list[str] = Field(default_factory=list)


class ExecutionMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_source: str
    decision_source: Literal["policy", "physics_fallback", "fixture"]
    promotion_status: PromotionStatus
    fallback_status: FallbackStatus = "not_attempted"
    fixture_status: FixtureStatus = "live"


class FallbackExecutionMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str | None = None
    state: FallbackStatus
    evidence_kind: str | None = None
    parent_audit_id: str | None = None
    result_audit_id: str | None = None
    runtime_seconds: float | None = None
    result_manifest_hash: str | None = None
    exact_proposal_match: bool = False
    reason_codes: list[str] = Field(default_factory=list)


class AdvisoryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    proposal_id: str
    audit_id: str
    verdict: Verdict
    model_status: ModelStatus
    reason_codes: list[str]
    predictions: PredictionSeries
    gates: GatesPayload
    counter_offer: CounterOfferPayload
    provenance: ProvenancePayload
    execution: ExecutionMetadata | None = None
    fallback: FallbackExecutionMetadata | None = None
    created_at: datetime = Field(default_factory=utc_now)
    latency_ms: float = Field(ge=0.0)

    @classmethod
    def mock_for_tests(cls, proposal_id: str) -> "AdvisoryResponse":
        predictions = PredictionSeries(
            v_min_pu=[0.98] * HORIZON_STEPS,
            v_max_pu=[1.02] * HORIZON_STEPS,
            worst_edge_loading_percent=[50.0] * HORIZON_STEPS,
            worst_trafo_loading_percent=[45.0] * HORIZON_STEPS,
            stress_score=[0.25] * HORIZON_STEPS,
        )
        gate = GateDecision(name="test", status="pass")
        offer = CounterOfferPayload(
            recommended_max_ev_kw_by_time=[12.0] * HORIZON_STEPS,
            original_kwh=10.0,
            served_kwh=10.0,
            deferred_kwh=0.0,
            curtailed_kwh=0.0,
            served_fraction=1.0,
            binding_constraints=[],
            energy_conservation_passed=True,
            gate_agreement=True,
            counter_offer_status="not_needed",
        )
        provenance = ProvenancePayload(
            model_id="mock_for_tests",
            model_status="mock",
            data_manifest_id="demo_fixture_v1",
            feature_schema_hash="test",
            snapshot_id="demo",
            adapter_kind="mock",
            model_source="mock_for_tests",
            promotion_status="mock",
        )
        return cls(
            proposal_id=proposal_id,
            audit_id="audit-test",
            verdict="CAUTIOUS",
            model_status="mock",
            reason_codes=["mock_model_blocks_confident_ok"],
            predictions=predictions,
            gates=GatesPayload(uq=gate, ood=gate, physics=gate, policy=gate),
            counter_offer=offer,
            provenance=provenance,
            execution=ExecutionMetadata(
                model_source="mock_for_tests",
                decision_source="policy",
                promotion_status="mock",
            ),
            latency_ms=0.0,
        )


class FallbackAdvisoryResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["available", "unavailable", "queued", "running", "complete", "failed", "cancelled"]
    source_kind: Literal["physics_fallback"] = "physics_fallback"
    evidence_kind: str
    proposal_id: str
    job_id: str | None = None
    parent_audit_id: str | None = None
    result_audit_id: str | None = None
    scenario_id: str | None = None
    opf_scenario_id: str | None = None
    exact_proposal_match: bool = False
    feasible: bool | None = None
    allowed_kw: float | None = None
    counter_offer: CounterOfferPayload | None = None
    repair_actions: list[str] = Field(default_factory=list)
    voltage_min_pu: float | None = None
    max_line_loading_percent: float | None = None
    max_trafo_loading_percent: float | None = None
    voltage_series: list[float | None] = Field(default_factory=list)
    line_loading_series: list[float | None] = Field(default_factory=list)
    trafo_loading_series: list[float | None] = Field(default_factory=list)
    solver_status: str | None = None
    ac_pf_validation_status: str | None = None
    all48_complete: bool | None = None
    energy_conservation_passed: bool | None = None
    requested_energy_kwh: float | None = None
    served_energy_kwh: float | None = None
    deferred_energy_kwh: float | None = None
    curtailed_energy_kwh: float | None = None
    runtime_seconds: float | None = None
    input_hash: str | None = None
    artifact_hash: str | None = None
    manifest_hash: str | None = None
    reason_codes: list[str] = Field(default_factory=list)
    message: str
    raw_summary: dict[str, Any] = Field(default_factory=dict)

    @field_validator("voltage_series", "line_loading_series", "trafo_loading_series")
    @classmethod
    def validate_optional_horizon(cls, value: list[float | None]) -> list[float | None]:
        if value and len(value) != HORIZON_STEPS:
            raise ValueError(f"expected exactly {HORIZON_STEPS} values when a fallback series is present")
        return value


class FallbackJobRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    job_type: Literal["opf_ac_pf_fallback"] = "opf_ac_pf_fallback"
    proposal_id: str
    proposal_hash: str
    state: FallbackJobState
    states: list[FallbackJobState] = Field(default_factory=list)
    station_id: str | None = None
    scenario_id: str | None = None
    parent_audit_id: str | None = None
    result_audit_id: str | None = None
    engine: str = "all48_radial_branch_flow_socp"
    queue_backend: str = "rq"
    duration_seconds: float | None = None
    request: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    events: list[dict[str, Any]] = Field(default_factory=list)
    fallback_result: FallbackAdvisoryResult | None = None
    error: str | None = None
    reason_codes: list[str] = Field(default_factory=list)
    deduplicated: bool = False
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class ActiveModelResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    adapter_kind: str
    model_status: ModelStatus
    feature_schema_hash: str
    data_manifest_id: str
    acceptance_status: str = "mock"
    model_role: Literal["primary_pf", "repair_candidate"] = "primary_pf"
    promotion_status: PromotionStatus = "mock"
    model_tier: Literal["proof", "best_start", "ultimate", "unclassified"] = "unclassified"
    limitations: list[str] = Field(default_factory=list)
    source_kind: Literal["mock", "surrogate", "physics_fallback", "fixture"] = "mock"


class ModelManifestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    adapter_kind: str
    model_status: ModelStatus
    acceptance_status: str
    model_role: Literal["primary_pf", "repair_candidate"] = "primary_pf"
    promotion_status: PromotionStatus = "candidate"
    model_tier: Literal["proof", "best_start", "ultimate", "unclassified"] = "unclassified"
    feature_schema_hash: str
    data_manifest_id: str
    artifact_hash: str | None = None
    calibration_hash: str | None = None
    ood_support_hash: str | None = None
    promotion_report_hash: str | None = None
    false_safe_threshold: float | None = None
    split_integrity: dict[str, Any] = Field(default_factory=dict)
    calibration_version: str = "none"
    metrics: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)


class EvaluationDetailResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audit_id: str
    proposal_id: str
    station_id: str | None = None
    scenario_id: str | None = None
    snapshot_id: str
    model_source: str
    decision_source: str
    promotion_status: PromotionStatus
    fixture_status: FixtureStatus = "live"
    request: dict[str, Any]
    response: dict[str, Any]
    gates: dict[str, Any]
    provenance: dict[str, Any]
    created_at: datetime


class SnapshotSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    snapshot_id: str
    area_id: str
    data_manifest_id: str
    horizon_steps: int = HORIZON_STEPS
    node_count: int
    edge_count: int
    thermal_capacity_kw: float
    topology_hash: str
    profile_hash: str
    source_kind: str = "demo"


class SnapshotListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    snapshots: list[SnapshotSummary]


class AuditRecord(BaseModel):
    audit_id: str
    proposal_id: str | None = None
    client_id: str | None = None
    request_hash: str
    response_hash: str | None = None
    model_id: str | None = None
    model_status: ModelStatus | None = None
    data_manifest_id: str | None = None
    schema_version: str = SCHEMA_VERSION
    gate_decisions: dict[str, Any] = Field(default_factory=dict)
    reason_codes: list[str] = Field(default_factory=list)
    verdict: Verdict | None = None
    counter_offer_status: CounterOfferStatus | None = None
    latency_ms: float = 0.0
    error_taxonomy: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class JobRecord(BaseModel):
    job_id: str
    proposal_id: str
    state: JobState
    states: list[JobState] = Field(default_factory=list)
    response: AdvisoryResponse | None = None
    error: str | None = None
    audit_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class MonitoringSummary(BaseModel):
    request_count: int
    success_count: int
    failure_count: int
    verdict_distribution: dict[str, int]
    ood_rate: float
    high_uncertainty_rate: float
    physics_failure_rate: float
    counter_offer_availability_rate: float
