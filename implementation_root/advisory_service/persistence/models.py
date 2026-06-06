from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class AdvisoryClientRow(Base):
    __tablename__ = "advisory_clients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_id: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    name: Mapped[str | None] = mapped_column(String(256), nullable=True)
    api_key_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    role: Mapped[str] = mapped_column(String(64), default="demo")
    disabled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class SnapshotRow(Base):
    __tablename__ = "snapshots"
    __table_args__ = (UniqueConstraint("snapshot_id", "area_id", name="uq_snapshots_snapshot_area"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    snapshot_id: Mapped[str] = mapped_column(String(256), index=True)
    area_id: Mapped[str] = mapped_column(String(256), index=True)
    data_manifest_id: Mapped[str] = mapped_column(String(256))
    topology_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    profile_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    source_kind: Mapped[str] = mapped_column(String(64), default="demo")
    source_uri_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class SnapshotNodeRow(Base):
    __tablename__ = "snapshot_nodes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    snapshot_pk: Mapped[int] = mapped_column(ForeignKey("snapshots.id"), index=True)
    node_id: Mapped[str] = mapped_column(String(256), index=True)
    node_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    feeder_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    depth_to_root: Mapped[float | None] = mapped_column(Float, nullable=True)
    base_p_kw: Mapped[float | None] = mapped_column(Float, nullable=True)
    base_q_kvar: Mapped[float | None] = mapped_column(Float, nullable=True)
    features_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class SnapshotEdgeRow(Base):
    __tablename__ = "snapshot_edges"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    snapshot_pk: Mapped[int] = mapped_column(ForeignKey("snapshots.id"), index=True)
    edge_id: Mapped[str] = mapped_column(String(256), index=True)
    from_node_id: Mapped[str | None] = mapped_column(String(256), nullable=True)
    to_node_id: Mapped[str | None] = mapped_column(String(256), nullable=True)
    edge_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    length_km: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_i_ka: Mapped[float | None] = mapped_column(Float, nullable=True)
    features_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class SnapshotProfileRow(Base):
    __tablename__ = "snapshot_profiles"
    __table_args__ = (UniqueConstraint("snapshot_pk", "step", name="uq_snapshot_profiles_step"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    snapshot_pk: Mapped[int] = mapped_column(ForeignKey("snapshots.id"), index=True)
    step: Mapped[int] = mapped_column(Integer)
    base_load_kw: Mapped[float] = mapped_column(Float)
    existing_ev_kw: Mapped[float] = mapped_column(Float)


class FeatureSchemaRow(Base):
    __tablename__ = "feature_schemas"

    schema_hash: Mapped[str] = mapped_column(String(128), primary_key=True)
    schema_version: Mapped[str] = mapped_column(String(256))
    node_columns_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    edge_columns_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    forbidden_columns_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ModelManifestRow(Base):
    __tablename__ = "model_manifests"

    model_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    adapter_kind: Mapped[str] = mapped_column(String(64))
    acceptance_status: Mapped[str] = mapped_column(String(64))
    model_role: Mapped[str] = mapped_column(String(64), default="primary_pf")
    promotion_status: Mapped[str] = mapped_column(String(64), default="candidate", index=True)
    artifact_uri_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    artifact_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    feature_schema_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    data_manifest_id: Mapped[str | None] = mapped_column(String(256), nullable=True)
    calibration_uri_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    calibration_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    ood_support_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    false_safe_threshold: Mapped[float | None] = mapped_column(Float, nullable=True)
    split_integrity_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    limitations_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    promoted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    promoted_by: Mapped[str | None] = mapped_column(String(128), nullable=True)


class ProposalRow(Base):
    __tablename__ = "proposals"

    proposal_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    client_id: Mapped[str] = mapped_column(String(128), index=True)
    snapshot_id: Mapped[str] = mapped_column(String(256), index=True)
    area_id: Mapped[str] = mapped_column(String(256), index=True)
    schema_version: Mapped[str] = mapped_column(String(128))
    request_hash: Mapped[str] = mapped_column(String(128), index=True)
    request_json_redacted: Mapped[dict[str, Any]] = mapped_column(JSON)
    requested_energy_kwh: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(64), default="COMPLETE")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ProposalScheduleStepRow(Base):
    __tablename__ = "proposal_schedule_steps"
    __table_args__ = (UniqueConstraint("proposal_id", "step", name="uq_proposal_schedule_step"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    proposal_id: Mapped[str] = mapped_column(ForeignKey("proposals.proposal_id"), index=True)
    step: Mapped[int] = mapped_column(Integer)
    ev_kw: Mapped[float] = mapped_column(Float)
    station_id: Mapped[str | None] = mapped_column(String(256), nullable=True)
    node_id: Mapped[str | None] = mapped_column(String(256), nullable=True)


class EvaluationRow(Base):
    __tablename__ = "evaluations"
    __table_args__ = (
        Index(
            "ix_evaluations_station_scenario_created",
            "station_id",
            "scenario_id",
            "created_at",
        ),
    )

    evaluation_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    proposal_id: Mapped[str] = mapped_column(ForeignKey("proposals.proposal_id"), index=True)
    audit_id: Mapped[str] = mapped_column(String(256), unique=True, index=True)
    station_id: Mapped[str | None] = mapped_column(String(256), nullable=True, index=True)
    scenario_id: Mapped[str | None] = mapped_column(String(512), nullable=True, index=True)
    snapshot_id: Mapped[str] = mapped_column(String(256), index=True)
    model_id: Mapped[str | None] = mapped_column(String(256), nullable=True)
    model_source: Mapped[str] = mapped_column(String(256), default="unknown")
    decision_source: Mapped[str] = mapped_column(String(64), default="policy")
    promotion_status: Mapped[str] = mapped_column(String(64), default="candidate", index=True)
    fixture_status: Mapped[str] = mapped_column(String(32), default="live")
    verdict: Mapped[str] = mapped_column(String(32), index=True)
    model_status: Mapped[str] = mapped_column(String(64))
    latency_ms: Mapped[float] = mapped_column(Float)
    response_hash: Mapped[str] = mapped_column(String(128), index=True)
    request_json_redacted: Mapped[dict[str, Any]] = mapped_column(JSON)
    response_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class PredictionStepRow(Base):
    __tablename__ = "prediction_steps"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    evaluation_id: Mapped[str] = mapped_column(ForeignKey("evaluations.evaluation_id"), index=True)
    step: Mapped[int] = mapped_column(Integer)
    v_min_pu: Mapped[float | None] = mapped_column(Float, nullable=True)
    v_max_pu: Mapped[float | None] = mapped_column(Float, nullable=True)
    worst_edge_loading_percent: Mapped[float | None] = mapped_column(Float, nullable=True)
    worst_trafo_loading_percent: Mapped[float | None] = mapped_column(Float, nullable=True)
    stress_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    binding_node_ids_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    binding_edge_ids_json: Mapped[list[str]] = mapped_column(JSON, default=list)


class GateDecisionRow(Base):
    __tablename__ = "gate_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    evaluation_id: Mapped[str] = mapped_column(ForeignKey("evaluations.evaluation_id"), index=True)
    gate_name: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(32))
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    reason_codes_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    details_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class CounterOfferRow(Base):
    __tablename__ = "counter_offers"

    counter_offer_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    evaluation_id: Mapped[str] = mapped_column(ForeignKey("evaluations.evaluation_id"), index=True)
    status: Mapped[str] = mapped_column(String(64))
    original_kwh: Mapped[float] = mapped_column(Float)
    served_kwh: Mapped[float] = mapped_column(Float)
    deferred_kwh: Mapped[float] = mapped_column(Float)
    curtailed_kwh: Mapped[float] = mapped_column(Float)
    served_fraction: Mapped[float] = mapped_column(Float)
    energy_conservation_passed: Mapped[bool] = mapped_column(Boolean)
    gate_agreement: Mapped[bool] = mapped_column(Boolean)
    binding_constraints_json: Mapped[list[str]] = mapped_column(JSON, default=list)


class CounterOfferStepRow(Base):
    __tablename__ = "counter_offer_steps"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    counter_offer_id: Mapped[str] = mapped_column(ForeignKey("counter_offers.counter_offer_id"), index=True)
    step: Mapped[int] = mapped_column(Integer)
    recommended_max_ev_kw: Mapped[float] = mapped_column(Float)


class ShiftSuggestionRow(Base):
    __tablename__ = "shift_suggestions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    counter_offer_id: Mapped[str] = mapped_column(ForeignKey("counter_offers.counter_offer_id"), index=True)
    from_step: Mapped[int] = mapped_column(Integer)
    to_step: Mapped[int] = mapped_column(Integer)
    shifted_kw: Mapped[float] = mapped_column(Float)
    shifted_kwh: Mapped[float] = mapped_column(Float)
    reason_codes_json: Mapped[list[str]] = mapped_column(JSON, default=list)


class JobRow(Base):
    __tablename__ = "jobs"
    __table_args__ = (
        Index("ix_jobs_type_proposal_hash", "job_type", "proposal_hash"),
        Index("ix_jobs_station_scenario_created", "station_id", "scenario_id", "created_at"),
    )

    job_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    job_type: Mapped[str] = mapped_column(String(64), default="advisory_evaluation", index=True)
    proposal_id: Mapped[str] = mapped_column(String(256), index=True)
    proposal_hash: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    station_id: Mapped[str | None] = mapped_column(String(256), nullable=True, index=True)
    scenario_id: Mapped[str | None] = mapped_column(String(512), nullable=True, index=True)
    parent_audit_id: Mapped[str | None] = mapped_column(String(256), nullable=True, index=True)
    result_audit_id: Mapped[str | None] = mapped_column(String(256), nullable=True, index=True)
    engine: Mapped[str | None] = mapped_column(String(128), nullable=True)
    queue_backend: Mapped[str | None] = mapped_column(String(64), nullable=True)
    state: Mapped[str] = mapped_column(String(64), index=True)
    states_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    request_json_redacted: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    result_json_redacted: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    events_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    reason_codes_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    fallback_result_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    response_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    audit_id: Mapped[str | None] = mapped_column(String(256), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AuditRecordRow(Base):
    __tablename__ = "audit_records"

    audit_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    event_type: Mapped[str] = mapped_column(String(64), default="evaluation")
    proposal_id: Mapped[str | None] = mapped_column(String(256), nullable=True, index=True)
    client_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    request_hash: Mapped[str] = mapped_column(String(128), index=True)
    response_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    error_taxonomy: Mapped[str | None] = mapped_column(String(128), nullable=True)
    reason_codes_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    gate_decisions_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    record_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    verdict: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    redaction_version: Mapped[str] = mapped_column(String(64), default="runtime_v1")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class MonitoringRollupRow(Base):
    __tablename__ = "monitoring_rollups"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    window_minutes: Mapped[int] = mapped_column(Integer)
    verdict_counts_json: Mapped[dict[str, int]] = mapped_column(JSON, default=dict)
    ood_rate: Mapped[float] = mapped_column(Float, default=0.0)
    uq_rate: Mapped[float] = mapped_column(Float, default=0.0)
    physics_failure_rate: Mapped[float] = mapped_column(Float, default=0.0)
    counter_offer_rate: Mapped[float] = mapped_column(Float, default=0.0)
    p50_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    p95_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
