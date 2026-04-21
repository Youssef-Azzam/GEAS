from __future__ import annotations

import hashlib
import uuid
from typing import Any

from sqlalchemy import select

from ..audit_log import hash_payload
from ..reason_codes import FORBIDDEN_RUNTIME_COLUMNS
from ..schemas import AdvisoryResponse, AuditRecord, EvaluationDetailResponse, FallbackJobRecord, JobRecord, utc_now
from ..security import redact_payload
from ..snapshot_store import GridSnapshot
from .database import DatabaseManager
from .models import (
    AuditRecordRow,
    CounterOfferRow,
    CounterOfferStepRow,
    EvaluationRow,
    FeatureSchemaRow,
    GateDecisionRow,
    JobRow,
    ModelManifestRow,
    PredictionStepRow,
    ProposalRow,
    ProposalScheduleStepRow,
    ShiftSuggestionRow,
    SnapshotEdgeRow,
    SnapshotNodeRow,
    SnapshotProfileRow,
    SnapshotRow,
)


class PersistentAdvisoryStore:
    def __init__(self, database_url: str) -> None:
        self.database = DatabaseManager(database_url)
        self.database.initialize()

    def table_names(self) -> set[str]:
        return self.database.table_names()

    def upsert_snapshot(self, snapshot: GridSnapshot, *, source_kind: str = "demo") -> None:
        payload = snapshot.runtime_input_payload()
        topology_hash = hash_payload({"nodes": payload["nodes"], "edges": payload["edges"]})
        profile_hash = hash_payload(
            {
                "base": payload["base_load_kw_by_step"],
                "existing_ev": payload["existing_ev_kw_by_step"],
            }
        )
        now = utc_now()
        with self.database.session() as session:
            row = session.execute(
                select(SnapshotRow).where(
                    SnapshotRow.snapshot_id == snapshot.snapshot_id,
                    SnapshotRow.area_id == snapshot.area_id,
                )
            ).scalar_one_or_none()
            if row is None:
                row = SnapshotRow(
                    snapshot_id=snapshot.snapshot_id,
                    area_id=snapshot.area_id,
                    data_manifest_id=snapshot.data_manifest_id,
                    topology_hash=topology_hash,
                    profile_hash=profile_hash,
                    source_kind=source_kind,
                    source_uri_hash=None,
                    metadata_json={"training_support": snapshot.training_support},
                    created_at=now,
                )
                session.add(row)
                session.flush()
                for node in payload["nodes"]:
                    session.add(
                        SnapshotNodeRow(
                            snapshot_pk=row.id,
                            node_id=str(node.get("node_id")),
                            node_type=_optional_str(node.get("node_type")),
                            feeder_id=_optional_str(node.get("feeder_id")),
                            depth_to_root=_optional_float(node.get("depth_to_root")),
                            base_p_kw=_optional_float(node.get("base_p_kw")),
                            base_q_kvar=_optional_float(node.get("base_q_kvar")),
                            features_json=node,
                        )
                    )
                for edge in payload["edges"]:
                    session.add(
                        SnapshotEdgeRow(
                            snapshot_pk=row.id,
                            edge_id=str(edge.get("edge_id")),
                            from_node_id=_optional_str(edge.get("from_node_id")),
                            to_node_id=_optional_str(edge.get("to_node_id")),
                            edge_type=_optional_str(edge.get("edge_type")),
                            length_km=_optional_float(edge.get("length_km")),
                            max_i_ka=_optional_float(edge.get("max_i_ka")),
                            features_json=edge,
                        )
                    )
                for step, (base_kw, existing_ev_kw) in enumerate(
                    zip(snapshot.base_load_kw_by_step, snapshot.existing_ev_kw_by_step, strict=True)
                ):
                    session.add(
                        SnapshotProfileRow(
                            snapshot_pk=row.id,
                            step=step,
                            base_load_kw=float(base_kw),
                            existing_ev_kw=float(existing_ev_kw),
                        )
                    )
            else:
                row.data_manifest_id = snapshot.data_manifest_id
                row.topology_hash = topology_hash
                row.profile_hash = profile_hash
                row.source_kind = source_kind
                row.metadata_json = {"training_support": snapshot.training_support}
            session.commit()

    def persist_feature_schema(self, *, schema_hash: str, schema_version: str, node_columns: list[str], edge_columns: list[str]) -> None:
        with self.database.session() as session:
            row = session.get(FeatureSchemaRow, schema_hash)
            if row is None:
                session.add(
                    FeatureSchemaRow(
                        schema_hash=schema_hash,
                        schema_version=schema_version,
                        node_columns_json=node_columns,
                        edge_columns_json=edge_columns,
                        forbidden_columns_json=sorted(FORBIDDEN_RUNTIME_COLUMNS),
                        created_at=utc_now(),
                    )
                )
            session.commit()

    def persist_model_manifest(self, manifest: Any) -> None:
        raw = manifest.model_dump(mode="json") if hasattr(manifest, "model_dump") else dict(manifest)
        artifact_uri = raw.get("artifact_uri")
        calibration_uri = raw.get("calibration_uri")
        with self.database.session() as session:
            session.merge(
                ModelManifestRow(
                    model_id=raw.get("model_id", "unknown"),
                    adapter_kind=raw.get("adapter_kind", "mock"),
                    acceptance_status=raw.get("acceptance_status", "missing"),
                    model_role=raw.get("model_role", "primary_pf"),
                    promotion_status=raw.get("promotion_status", "candidate"),
                    artifact_uri_hash=_hash_optional(artifact_uri),
                    artifact_hash=raw.get("artifact_hash"),
                    feature_schema_hash=raw.get("feature_schema_hash"),
                    data_manifest_id=raw.get("data_manifest_id"),
                    calibration_uri_hash=_hash_optional(calibration_uri),
                    calibration_hash=raw.get("calibration_hash"),
                    ood_support_hash=raw.get("ood_support_hash"),
                    false_safe_threshold=_optional_float(raw.get("false_safe_threshold")),
                    split_integrity_json=raw.get("split_integrity") or {},
                    metrics_json=raw.get("metrics") or {},
                    limitations_json=raw.get("limitations") or [],
                    promoted_at=utc_now() if raw.get("acceptance_status") == "accepted" else None,
                    promoted_by=raw.get("promoted_by"),
                )
            )
            session.commit()

    def persist_audit(self, record: AuditRecord) -> None:
        dumped = record.model_dump(mode="json")
        with self.database.session() as session:
            session.merge(
                AuditRecordRow(
                    audit_id=record.audit_id,
                    event_type="failure" if record.error_taxonomy else "evaluation",
                    proposal_id=record.proposal_id,
                    client_id=record.client_id,
                    request_hash=record.request_hash,
                    response_hash=record.response_hash,
                    error_taxonomy=record.error_taxonomy,
                    reason_codes_json=list(record.reason_codes),
                    gate_decisions_json=record.gate_decisions,
                    record_json=dumped,
                    verdict=record.verdict,
                    latency_ms=float(record.latency_ms),
                    redaction_version="runtime_v1",
                    created_at=record.created_at,
                )
            )
            session.commit()

    def persist_evaluation(
        self,
        *,
        proposal: Any,
        response: AdvisoryResponse,
        request_hash: str,
        response_hash: str,
        snapshot: GridSnapshot,
    ) -> None:
        now = response.created_at
        response_json = response.model_dump(mode="json")
        request_json_redacted = redact_payload(proposal.model_dump(mode="json"))
        schedule = sorted(proposal.submitted_schedule, key=lambda item: item.step)
        evaluation_id = f"eval-{uuid.uuid4().hex[:16]}"
        counter_offer_id = f"counter-{uuid.uuid4().hex[:16]}"
        station_id = _proposal_station_id(proposal)
        scenario_id = _optional_str(proposal.metadata.get("scenario_id") or proposal.metadata.get("requested_scenario_id"))
        execution = response.execution
        model_source = execution.model_source if execution is not None else response.provenance.model_source
        decision_source = execution.decision_source if execution is not None else response.provenance.decision_source
        promotion_status = execution.promotion_status if execution is not None else response.provenance.promotion_status
        fixture_status = execution.fixture_status if execution is not None else response.provenance.fixture_status
        with self.database.session() as session:
            session.merge(
                ProposalRow(
                    proposal_id=proposal.proposal_id,
                    client_id=proposal.client_id,
                    snapshot_id=snapshot.snapshot_id,
                    area_id=snapshot.area_id,
                    schema_version=proposal.schema_version,
                    request_hash=request_hash,
                    request_json_redacted=request_json_redacted,
                    requested_energy_kwh=float(proposal.requested_energy_kwh),
                    status="COMPLETE",
                    created_at=now,
                )
            )
            session.flush()
            existing_steps = session.execute(
                select(ProposalScheduleStepRow).where(ProposalScheduleStepRow.proposal_id == proposal.proposal_id)
            ).scalars().all()
            for item in existing_steps:
                session.delete(item)
            session.flush()
            for step in schedule:
                session.add(
                    ProposalScheduleStepRow(
                        proposal_id=proposal.proposal_id,
                        step=step.step,
                        ev_kw=float(step.ev_kw),
                        station_id=step.station_id,
                        node_id=step.node_id,
                    )
                )
            session.add(
                EvaluationRow(
                    evaluation_id=evaluation_id,
                    proposal_id=proposal.proposal_id,
                    audit_id=response.audit_id,
                    station_id=station_id,
                    scenario_id=scenario_id,
                    snapshot_id=snapshot.snapshot_id,
                    model_id=response.provenance.model_id,
                    model_source=model_source,
                    decision_source=decision_source,
                    promotion_status=promotion_status,
                    fixture_status=fixture_status,
                    verdict=response.verdict,
                    model_status=response.model_status,
                    latency_ms=response.latency_ms,
                    response_hash=response_hash,
                    request_json_redacted=request_json_redacted,
                    response_json=response_json,
                    created_at=now,
                )
            )
            session.flush()
            predictions = response.predictions
            for step in range(len(predictions.v_min_pu)):
                session.add(
                    PredictionStepRow(
                        evaluation_id=evaluation_id,
                        step=step,
                        v_min_pu=predictions.v_min_pu[step],
                        v_max_pu=predictions.v_max_pu[step],
                        worst_edge_loading_percent=predictions.worst_edge_loading_percent[step],
                        worst_trafo_loading_percent=predictions.worst_trafo_loading_percent[step],
                        stress_score=predictions.stress_score[step],
                        binding_node_ids_json=predictions.binding_node_ids_by_time[step],
                        binding_edge_ids_json=predictions.binding_edge_ids_by_time[step],
                    )
                )
            for gate in (response.gates.uq, response.gates.ood, response.gates.physics, response.gates.policy):
                session.add(
                    GateDecisionRow(
                        evaluation_id=evaluation_id,
                        gate_name=gate.name,
                        status=gate.status,
                        score=gate.score,
                        reason_codes_json=gate.reason_codes,
                        details_json=gate.details,
                    )
                )
            offer = response.counter_offer
            session.add(
                CounterOfferRow(
                    counter_offer_id=counter_offer_id,
                    evaluation_id=evaluation_id,
                    status=offer.counter_offer_status,
                    original_kwh=offer.original_kwh,
                    served_kwh=offer.served_kwh,
                    deferred_kwh=offer.deferred_kwh,
                    curtailed_kwh=offer.curtailed_kwh,
                    served_fraction=offer.served_fraction,
                    energy_conservation_passed=offer.energy_conservation_passed,
                    gate_agreement=offer.gate_agreement,
                    binding_constraints_json=offer.binding_constraints,
                )
            )
            session.flush()
            for step, cap in enumerate(offer.recommended_max_ev_kw_by_time):
                session.add(CounterOfferStepRow(counter_offer_id=counter_offer_id, step=step, recommended_max_ev_kw=float(cap)))
            for suggestion in offer.shift_suggestions:
                session.add(
                    ShiftSuggestionRow(
                        counter_offer_id=counter_offer_id,
                        from_step=suggestion.from_step,
                        to_step=suggestion.to_step,
                        shifted_kw=suggestion.shifted_kw,
                        shifted_kwh=suggestion.shifted_kwh,
                        reason_codes_json=suggestion.reason_codes,
                    )
                )
            session.commit()

    def get_response(self, proposal_id: str) -> AdvisoryResponse | None:
        with self.database.session() as session:
            row = session.execute(
                select(EvaluationRow)
                .where(EvaluationRow.proposal_id == proposal_id)
                .order_by(EvaluationRow.created_at.desc())
                .limit(1)
            ).scalar_one_or_none()
            if row is None:
                return None
            return AdvisoryResponse.model_validate(row.response_json)

    def get_response_by_audit(self, audit_id: str) -> AdvisoryResponse | None:
        with self.database.session() as session:
            row = session.execute(
                select(EvaluationRow)
                .where(EvaluationRow.audit_id == audit_id)
                .order_by(EvaluationRow.created_at.desc())
                .limit(1)
            ).scalar_one_or_none()
            if row is None:
                return None
            return AdvisoryResponse.model_validate(row.response_json)

    def find_responses(
        self,
        *,
        station_id: str | None = None,
        scenario_id: str | None = None,
        limit: int = 20,
    ) -> list[AdvisoryResponse]:
        bounded_limit = max(1, min(int(limit), 100))
        with self.database.session() as session:
            rows = session.execute(
                _evaluation_search_query(station_id=station_id, scenario_id=scenario_id)
                .order_by(EvaluationRow.created_at.desc(), EvaluationRow.audit_id.desc())
                .limit(bounded_limit)
            ).scalars().all()
            return [AdvisoryResponse.model_validate(row.response_json) for row in rows]

    def get_evaluation_detail(self, audit_id: str) -> EvaluationDetailResponse | None:
        with self.database.session() as session:
            row = session.execute(
                select(EvaluationRow).where(EvaluationRow.audit_id == audit_id).limit(1)
            ).scalar_one_or_none()
            if row is None:
                return None
            response = AdvisoryResponse.model_validate(row.response_json)
            return EvaluationDetailResponse(
                audit_id=row.audit_id,
                proposal_id=row.proposal_id,
                station_id=row.station_id,
                scenario_id=row.scenario_id,
                snapshot_id=row.snapshot_id,
                model_source=row.model_source,
                decision_source=row.decision_source,
                promotion_status=row.promotion_status,
                fixture_status=row.fixture_status,
                request=redact_payload(row.request_json_redacted),
                response=redact_payload(row.response_json),
                gates=redact_payload(response.gates.model_dump(mode="json")),
                provenance=redact_payload(response.provenance.model_dump(mode="json")),
                created_at=row.created_at,
            )

    def get_audit(self, audit_id: str) -> AuditRecord | None:
        with self.database.session() as session:
            row = session.get(AuditRecordRow, audit_id)
            if row is None:
                return None
            return AuditRecord.model_validate(row.record_json)

    def list_audits(self) -> list[AuditRecord]:
        with self.database.session() as session:
            rows = session.execute(select(AuditRecordRow).order_by(AuditRecordRow.created_at)).scalars().all()
            return [AuditRecord.model_validate(row.record_json) for row in rows]

    def persist_job(self, job: JobRecord) -> None:
        response_json = None if job.response is None else job.response.model_dump(mode="json")
        with self.database.session() as session:
            session.merge(
                JobRow(
                    job_id=job.job_id,
                    job_type="advisory_evaluation",
                    proposal_id=job.proposal_id,
                    state=job.state,
                    states_json=list(job.states),
                    response_json=response_json,
                    error=job.error,
                    audit_id=job.audit_id,
                    created_at=job.created_at,
                    updated_at=job.updated_at,
                    completed_at=utc_now() if job.state in {"COMPLETE", "FAILED", "CANCELLED"} else None,
                )
            )
            session.commit()

    def get_job(self, job_id: str) -> JobRecord | None:
        with self.database.session() as session:
            row = session.get(JobRow, job_id)
            if row is None or row.job_type != "advisory_evaluation":
                return None
            payload = {
                "job_id": row.job_id,
                "proposal_id": row.proposal_id,
                "state": row.state,
                "states": row.states_json,
                "response": row.response_json,
                "error": row.error,
                "audit_id": row.audit_id,
                "created_at": row.created_at,
                "updated_at": row.updated_at,
            }
            return JobRecord.model_validate(payload)

    def persist_fallback_job(self, job: FallbackJobRecord) -> None:
        fallback_result_json = (
            None if job.fallback_result is None else job.fallback_result.model_dump(mode="json")
        )
        with self.database.session() as session:
            session.merge(
                JobRow(
                    job_id=job.job_id,
                    job_type=job.job_type,
                    proposal_id=job.proposal_id,
                    proposal_hash=job.proposal_hash,
                    station_id=job.station_id,
                    scenario_id=job.scenario_id,
                    parent_audit_id=job.parent_audit_id,
                    result_audit_id=job.result_audit_id,
                    engine=job.engine,
                    queue_backend=job.queue_backend,
                    state=job.state,
                    states_json=list(job.states),
                    request_json_redacted=dict(job.request),
                    result_json_redacted=dict(job.result),
                    events_json=list(job.events),
                    reason_codes_json=list(job.reason_codes),
                    fallback_result_json=fallback_result_json,
                    duration_seconds=job.duration_seconds,
                    response_json=None,
                    error=job.error,
                    audit_id=job.result_audit_id or job.parent_audit_id,
                    created_at=job.created_at,
                    updated_at=job.updated_at,
                    completed_at=utc_now() if job.state in {"complete", "failed", "cancelled"} else None,
                )
            )
            session.commit()

    def get_fallback_job(self, job_id: str) -> FallbackJobRecord | None:
        with self.database.session() as session:
            row = session.get(JobRow, job_id)
            if row is None or row.job_type != "opf_ac_pf_fallback":
                return None
            return _fallback_job_from_row(row)

    def find_fallback_job_by_hash(self, proposal_hash: str) -> FallbackJobRecord | None:
        with self.database.session() as session:
            row = session.execute(
                select(JobRow)
                .where(
                    JobRow.job_type == "opf_ac_pf_fallback",
                    JobRow.proposal_hash == proposal_hash,
                )
                .order_by(JobRow.created_at.desc(), JobRow.job_id.desc())
                .limit(1)
            ).scalar_one_or_none()
            return None if row is None else _fallback_job_from_row(row)


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)


def _optional_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _hash_optional(value: Any) -> str | None:
    if value is None:
        return None
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def _proposal_station_id(proposal: Any) -> str | None:
    metadata_station = proposal.metadata.get("station_id")
    if metadata_station:
        return str(metadata_station)
    for step in sorted(proposal.submitted_schedule, key=lambda item: item.step):
        if step.station_id:
            return str(step.station_id)
    return None


def _evaluation_search_query(*, station_id: str | None, scenario_id: str | None):
    query = select(EvaluationRow)
    if station_id is not None:
        query = query.where(EvaluationRow.station_id == str(station_id))
    if scenario_id is not None:
        query = query.where(EvaluationRow.scenario_id == str(scenario_id))
    return query


def _fallback_job_from_row(row: JobRow) -> FallbackJobRecord:
    return FallbackJobRecord.model_validate(
        {
            "job_id": row.job_id,
            "job_type": row.job_type,
            "proposal_id": row.proposal_id,
            "proposal_hash": row.proposal_hash,
            "state": row.state,
            "states": row.states_json or [],
            "station_id": row.station_id,
            "scenario_id": row.scenario_id,
            "parent_audit_id": row.parent_audit_id,
            "result_audit_id": row.result_audit_id,
            "engine": row.engine or "all48_radial_branch_flow_socp",
            "queue_backend": row.queue_backend or "rq",
            "duration_seconds": row.duration_seconds,
            "request": row.request_json_redacted or {},
            "result": row.result_json_redacted or {},
            "events": row.events_json or [],
            "fallback_result": row.fallback_result_json,
            "error": row.error,
            "reason_codes": row.reason_codes_json or [],
            "created_at": row.created_at,
            "updated_at": row.updated_at,
        }
    )
