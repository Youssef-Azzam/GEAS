from __future__ import annotations

import time
from typing import Any

from .audit_log import AuditLogger, hash_payload
from .config import AdvisorySettings, DEFAULT_SETTINGS
from .counter_offer import CounterOfferEngine
from .feature_builder import FeatureBuilder
from .fallback_engine import OpfEvidenceFallbackEngine
from .fallback_jobs import FallbackJobCoordinator
from .job_queue import InProcessJobQueue
from .job_store import JobStore
from .model_registry import ModelRegistry
from .monitoring import monitoring_summary
from .physics_gate import PhysicsGate
from .policy_engine import PolicyEngine
from .policy_engine import PolicyDecision
from .reason_codes import MODEL_EXECUTION_FAILED, PHYSICS_FALLBACK_UNAVAILABLE
from .schemas import (
    ActiveModelResponse,
    AdvisoryResponse,
    AuditRecord,
    CounterOfferPayload,
    ExecutionMetadata,
    FallbackAdvisoryResult,
    FallbackExecutionMetadata,
    FallbackJobRecord,
    GateDecision,
    GatesPayload,
    MonitoringSummary,
    PredictionSeries,
    ProvenancePayload,
    ProposalRequest,
    SnapshotListResponse,
    SnapshotSummary,
)
from .snapshot_store import SnapshotNotFoundError, SnapshotStore
from .surrogate_adapters import SurrogateAdapterError
from .uq_ood import OODGate, UQGate


class AdvisoryService:
    def __init__(
        self,
        *,
        settings: AdvisorySettings | None = None,
        snapshot_store: SnapshotStore | None = None,
        model_registry: ModelRegistry | None = None,
        audit_logger: AuditLogger | None = None,
        job_store: JobStore | None = None,
        fallback_job_coordinator: FallbackJobCoordinator | None = None,
    ) -> None:
        self.settings = settings or DEFAULT_SETTINGS
        self.snapshot_store = snapshot_store or self._build_snapshot_store()
        self.model_registry = model_registry or ModelRegistry(self.settings.model_registry_dir)
        self.audit_logger = audit_logger or AuditLogger(self.settings.audit_log_path)
        self.job_store = job_store or JobStore(self.settings.job_store_path)
        self.job_queue = InProcessJobQueue(self.job_store)
        self.feature_builder = FeatureBuilder()
        self.uq_gate = UQGate()
        self.ood_gate = OODGate()
        self.physics_gate = PhysicsGate()
        self.policy_engine = PolicyEngine()
        self.counter_offer_engine = CounterOfferEngine()
        self._responses: dict[str, AdvisoryResponse] = {}
        self.persistence = self._build_persistence()
        self.fallback_jobs = fallback_job_coordinator or FallbackJobCoordinator(
            settings=self.settings,
            persistence=self.persistence,
        )
        if fallback_job_coordinator is not None and fallback_job_coordinator.persistence is None:
            fallback_job_coordinator.persistence = self.persistence
        self.fallback_engine = OpfEvidenceFallbackEngine(
            self.settings.opf_overlay_manifest_path,
            result_lookup=self.fallback_jobs.result_for_proposal,
        )
        self._seed_persistence()

    def health(self) -> dict[str, Any]:
        model = self.active_model()
        return {
            "status": "ok",
            "service": "runtime_grid_ev_advisory",
            "service_version": self.settings.service_version,
            "schema_version": self.settings.schema_version,
            "active_model_id": model.model_id,
            "model_status": model.model_status,
        }

    def active_model(self) -> ActiveModelResponse:
        return self.model_registry.active_model_response()

    def model_manifest(self, model_id: str):
        return self.model_registry.manifest_response(model_id)

    def list_snapshots(self) -> SnapshotListResponse:
        return SnapshotListResponse(
            snapshots=[SnapshotSummary.model_validate(snapshot.summary()) for snapshot in self.snapshot_store.list()]
        )

    def snapshot_summary(self, snapshot_id: str, area_id: str | None = None) -> SnapshotSummary | None:
        snapshot = self.snapshot_store.get(snapshot_id, area_id)
        if snapshot is None:
            return None
        return SnapshotSummary.model_validate(snapshot.summary())

    def evaluate(self, proposal: ProposalRequest) -> AdvisoryResponse:
        started = time.perf_counter()
        request_hash = hash_payload(proposal.model_dump(mode="json"))
        try:
            snapshot = self.snapshot_store.load(proposal.snapshot_id, proposal.area_id)
            bundle = self.feature_builder.build(snapshot, proposal)
            adapter = self.model_registry.adapter()
            manifest = self.model_registry.active_manifest()
            fixture_request = bool(proposal.metadata.get("source_fixture") or proposal.metadata.get("fixture_kind"))
            prediction = None
            model_error: str | None = None
            try:
                prediction = adapter.predict(proposal, snapshot, bundle)
            except (SurrogateAdapterError, RuntimeError, ValueError) as exc:
                model_error = str(exc) or type(exc).__name__

            fallback: FallbackAdvisoryResult | None = None
            fallback_job: FallbackJobRecord | None = None
            fallback_used = False
            fallback_metadata: FallbackExecutionMetadata | None = None

            if prediction is None:
                uq = GateDecision(
                    name="uq",
                    status="fail",
                    reason_codes=[MODEL_EXECUTION_FAILED],
                    details={"model_error": model_error},
                )
                ood = self.ood_gate.evaluate(proposal, snapshot, bundle)
                physics = GateDecision(
                    name="physics",
                    status="fail",
                    reason_codes=[MODEL_EXECUTION_FAILED],
                    details={"model_error": model_error},
                )
                fallback = self.fallback_engine.evaluate(proposal)
                if _is_exact_completed_fallback(fallback):
                    fallback_used = True
                    decision = _decision_from_exact_fallback(fallback)
                    response_predictions = _predictions_from_fallback(fallback)
                    counter_offer = fallback.counter_offer or _unavailable_counter_offer(proposal)
                    decision_source = "physics_fallback"
                    fallback_status = "complete"
                    source_kind = "physics_fallback"
                    response_model_status = "physics_fallback"
                else:
                    fallback_job = None if fixture_request else self.fallback_jobs.submit(
                        proposal,
                        trigger_reason_codes=[MODEL_EXECUTION_FAILED, *(fallback.reason_codes or [])],
                    )
                    queued = fallback_job is not None and fallback_job.state in {"queued", "running"}
                    reason_codes = [
                        MODEL_EXECUTION_FAILED,
                        *(fallback.reason_codes or []),
                        *(["physics_fallback_queued"] if queued else [PHYSICS_FALLBACK_UNAVAILABLE]),
                    ]
                    decision = PolicyDecision(
                        verdict="REJECT",
                        reason_codes=_unique(reason_codes),
                        binding_constraints=["model_execution", "fallback_pending" if queued else "fallback_unavailable"],
                    )
                    response_predictions = _unavailable_predictions()
                    counter_offer = _unavailable_counter_offer(proposal)
                    decision_source = "policy"
                    fallback_status = "queued" if queued else "unavailable"
                    source_kind = manifest.source_kind
                    response_model_status = "checkpoint_failed"
            else:
                uq = self.uq_gate.evaluate(prediction)
                ood = self.ood_gate.evaluate(proposal, snapshot, bundle)
                physics = self.physics_gate.evaluate(prediction.predictions)
                decision = self.policy_engine.decide(
                    proposal=proposal,
                    prediction=prediction,
                    uq_gate=uq,
                    ood_gate=ood,
                    physics_gate=physics,
                )
                fallback_required = (
                    not fixture_request
                    and any(gate.status == "fail" for gate in (uq, ood, physics))
                )
                fallback = self.fallback_engine.evaluate(proposal) if fallback_required else None
                if fallback_required:
                    if fallback is not None and _is_exact_completed_fallback(fallback):
                        fallback_used = True
                        decision = _decision_from_exact_fallback(fallback)
                        response_predictions = _predictions_from_fallback(fallback)
                        counter_offer = fallback.counter_offer or _unavailable_counter_offer(proposal)
                        decision_source = "physics_fallback"
                        fallback_status = "complete"
                        source_kind = "physics_fallback"
                        response_model_status = "physics_fallback"
                    else:
                        fallback_job = self.fallback_jobs.submit(
                            proposal,
                            trigger_reason_codes=[
                                *decision.reason_codes,
                                *((fallback.reason_codes if fallback is not None else []) or []),
                            ],
                        )
                        queued = fallback_job.state in {"queued", "running"}
                        high_severity = physics.status == "fail"
                        decision = PolicyDecision(
                            verdict="REJECT" if high_severity or not queued else "CAUTIOUS",
                            reason_codes=_unique(
                                [
                                    *decision.reason_codes,
                                    *((fallback.reason_codes if fallback is not None else []) or []),
                                    *(["physics_fallback_queued"] if queued else [PHYSICS_FALLBACK_UNAVAILABLE]),
                                ]
                            ),
                            binding_constraints=_unique(
                                [*decision.binding_constraints, "fallback_pending" if queued else "fallback_unavailable"]
                            ),
                        )
                        response_predictions = prediction.predictions
                        counter_offer = _unavailable_counter_offer(proposal)
                        decision_source = "policy"
                        fallback_status = "queued" if queued else "unavailable"
                        source_kind = manifest.source_kind
                        response_model_status = prediction.model_status
                else:
                    response_predictions = prediction.predictions
                    counter_offer = self.counter_offer_engine.build(proposal, prediction.predictions, decision)
                    decision_source = "policy"
                    fallback_status = "not_attempted"
                    source_kind = manifest.source_kind
                    response_model_status = prediction.model_status

            if fallback_used and fallback is not None:
                fallback_metadata = _fallback_metadata_from_result(fallback)
            elif fallback_job is not None:
                fallback_metadata = _fallback_metadata_from_job(fallback_job, fallback)
            elif fallback is not None and fallback.status == "available":
                fallback_metadata = _fallback_metadata_from_result(fallback, state="available")

            if fixture_request:
                decision_source = "fixture"
                source_kind = "fixture"
                response_model_status = "fixture"
            policy_gate = GateDecision(
                name="policy",
                status="pass" if decision.verdict == "OK" else ("fail" if decision.verdict == "REJECT" else "warn"),
                reason_codes=decision.reason_codes,
            )
            latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
            provenance = ProvenancePayload(
                model_id=prediction.model_id if prediction is not None else manifest.model_id,
                model_status=response_model_status,
                data_manifest_id=snapshot.data_manifest_id,
                feature_schema_hash=bundle.feature_schema_hash,
                snapshot_id=snapshot.snapshot_id,
                adapter_kind=str(prediction.diagnostics.get("adapter_kind") or "unknown") if prediction is not None else manifest.adapter_kind,
                source_kind=source_kind,
                calibration_version=manifest.calibration_version,
                model_source=manifest.model_id,
                decision_source=decision_source,
                promotion_status=(
                    "fixture"
                    if fixture_request
                    else ("fallback" if fallback_used else manifest.promotion_status)
                ),
                fallback_status=fallback_status,
                fixture_status="fixture" if fixture_request else "live",
                limitations=list(manifest.limitations),
            )
            execution = ExecutionMetadata(
                model_source=manifest.model_id,
                decision_source=decision_source,
                promotion_status=provenance.promotion_status,
                fallback_status=fallback_status,
                fixture_status="fixture" if fixture_request else "live",
            )
            response_without_audit = {
                "proposal_id": proposal.proposal_id,
                "verdict": decision.verdict,
                "model_status": response_model_status,
                "reason_codes": decision.reason_codes,
                "execution": execution.model_dump(mode="json"),
                "fallback": None if fallback_metadata is None else fallback_metadata.model_dump(mode="json"),
            }
            audit = self.audit_logger.record(
                {
                    "proposal_id": proposal.proposal_id,
                    "client_id": proposal.client_id,
                    "request_hash": request_hash,
                    "response_hash": hash_payload(response_without_audit),
                    "model_id": prediction.model_id if prediction is not None else manifest.model_id,
                    "model_status": response_model_status,
                    "data_manifest_id": snapshot.data_manifest_id,
                    "gate_decisions": {
                        "uq": uq.model_dump(mode="json"),
                        "ood": ood.model_dump(mode="json"),
                        "physics": physics.model_dump(mode="json"),
                        "policy": policy_gate.model_dump(mode="json"),
                    },
                    "reason_codes": decision.reason_codes,
                    "verdict": decision.verdict,
                    "counter_offer_status": counter_offer.counter_offer_status,
                    "latency_ms": latency_ms,
                }
            )
            if fallback_job is not None:
                fallback_job = self.fallback_jobs.attach_parent_audit(fallback_job.job_id, audit.audit_id)
                if fallback_metadata is not None:
                    fallback_metadata = fallback_metadata.model_copy(update={"parent_audit_id": audit.audit_id})
            response = AdvisoryResponse(
                proposal_id=proposal.proposal_id,
                audit_id=audit.audit_id,
                verdict=decision.verdict,
                model_status=response_model_status,
                reason_codes=decision.reason_codes,
                predictions=response_predictions,
                gates=GatesPayload(uq=uq, ood=ood, physics=physics, policy=policy_gate),
                counter_offer=counter_offer,
                provenance=provenance,
                execution=execution,
                fallback=fallback_metadata,
                latency_ms=latency_ms,
            )
            self._responses[proposal.proposal_id] = response
            if self.persistence is not None:
                self.persistence.persist_audit(audit)
                self.persistence.persist_evaluation(
                    proposal=proposal,
                    response=response,
                    request_hash=request_hash,
                    response_hash=audit.response_hash or hash_payload(response.model_dump(mode="json")),
                    snapshot=snapshot,
                )
            return response
        except SnapshotNotFoundError as exc:
            audit = self.record_failure(proposal, exc.error_code, started, request_hash)
            exc.audit_id = audit.audit_id
            raise

    def record_failure(
        self,
        proposal: ProposalRequest | None,
        error_code: str,
        started: float | None = None,
        request_hash: str | None = None,
    ) -> AuditRecord:
        audit = self.audit_logger.record(
            {
                "proposal_id": None if proposal is None else proposal.proposal_id,
                "client_id": None if proposal is None else proposal.client_id,
                "request_hash": request_hash or hash_payload({}),
                "reason_codes": [error_code],
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 4) if started else 0.0,
                "error_taxonomy": error_code,
            }
        )
        if self.persistence is not None:
            self.persistence.persist_audit(audit)
        return audit

    def counter_offer(self, proposal: ProposalRequest):
        return self.evaluate(proposal).counter_offer

    def fallback_evaluate(self, proposal: ProposalRequest):
        return self.fallback_engine.evaluate(proposal)

    def submit_fallback_job(self, proposal: ProposalRequest) -> FallbackJobRecord:
        return self.fallback_jobs.submit(proposal)

    def get_fallback_job(self, job_id: str) -> FallbackJobRecord | None:
        return self.fallback_jobs.get(job_id)

    def cancel_fallback_job(self, job_id: str) -> FallbackJobRecord | None:
        return self.fallback_jobs.cancel(job_id)

    def finalize_fallback_result(
        self,
        proposal: ProposalRequest,
        result: FallbackAdvisoryResult,
        *,
        parent_audit_id: str | None,
    ) -> AdvisoryResponse:
        if not _is_exact_completed_fallback(result):
            raise ValueError("Only exact completed OPF/AC-PF results can create a final fallback evaluation.")
        started = time.perf_counter()
        request_hash = hash_payload(proposal.model_dump(mode="json"))
        snapshot = self.snapshot_store.load(proposal.snapshot_id, proposal.area_id)
        bundle = self.feature_builder.build(snapshot, proposal)
        decision = _decision_from_exact_fallback(result)
        physics_gate = GateDecision(
            name="physics",
            status="pass" if result.feasible is True else "fail",
            reason_codes=list(result.reason_codes),
            details={
                "solver_status": result.solver_status,
                "ac_pf_validation_status": result.ac_pf_validation_status,
                "all48_complete": result.all48_complete,
                "energy_conservation_passed": result.energy_conservation_passed,
            },
        )
        inherited_gate = GateDecision(
            name="fallback_exact_match",
            status="pass",
            reason_codes=["exact_proposal_hash_match"],
        )
        policy_gate = GateDecision(
            name="policy",
            status="pass" if decision.verdict == "OK" else "fail",
            reason_codes=decision.reason_codes,
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
        provenance = ProvenancePayload(
            model_id="opf_ac_pf_fallback_worker",
            model_status="physics_fallback",
            data_manifest_id=snapshot.data_manifest_id,
            feature_schema_hash=bundle.feature_schema_hash,
            snapshot_id=snapshot.snapshot_id,
            adapter_kind="all48_radial_branch_flow_socp",
            source_kind="physics_fallback",
            calibration_version="not_applicable",
            model_source="opf_ac_pf_fallback_worker",
            decision_source="physics_fallback",
            promotion_status="fallback",
            fallback_status="complete",
            fixture_status="live",
            limitations=[
                "Exact proposal-hash physics validation; not utility operational approval.",
                "Station/PCC mapping is accepted only when the submitted node exists exactly in topology.",
            ],
        )
        execution = ExecutionMetadata(
            model_source="opf_ac_pf_fallback_worker",
            decision_source="physics_fallback",
            promotion_status="fallback",
            fallback_status="complete",
            fixture_status="live",
        )
        audit = self.audit_logger.record(
            {
                "proposal_id": proposal.proposal_id,
                "client_id": proposal.client_id,
                "request_hash": request_hash,
                "response_hash": hash_payload(
                    {
                        "proposal_id": proposal.proposal_id,
                        "verdict": decision.verdict,
                        "fallback_manifest_hash": result.manifest_hash,
                    }
                ),
                "model_id": "opf_ac_pf_fallback_worker",
                "model_status": "physics_fallback",
                "data_manifest_id": snapshot.data_manifest_id,
                "gate_decisions": {
                    "uq": inherited_gate.model_dump(mode="json"),
                    "ood": inherited_gate.model_dump(mode="json"),
                    "physics": physics_gate.model_dump(mode="json"),
                    "policy": policy_gate.model_dump(mode="json"),
                },
                "reason_codes": decision.reason_codes,
                "verdict": decision.verdict,
                "counter_offer_status": (
                    result.counter_offer.counter_offer_status
                    if result.counter_offer is not None
                    else "unavailable"
                ),
                "latency_ms": latency_ms,
            }
        )
        finalized_result = result.model_copy(
            update={
                "parent_audit_id": parent_audit_id,
                "result_audit_id": audit.audit_id,
            }
        )
        response = AdvisoryResponse(
            proposal_id=proposal.proposal_id,
            audit_id=audit.audit_id,
            verdict=decision.verdict,
            model_status="physics_fallback",
            reason_codes=decision.reason_codes,
            predictions=_predictions_from_fallback(finalized_result),
            gates=GatesPayload(
                uq=inherited_gate,
                ood=inherited_gate,
                physics=physics_gate,
                policy=policy_gate,
            ),
            counter_offer=finalized_result.counter_offer or _unavailable_counter_offer(proposal),
            provenance=provenance,
            execution=execution,
            fallback=_fallback_metadata_from_result(finalized_result),
            latency_ms=latency_ms,
        )
        self._responses[f"{proposal.proposal_id}::{audit.audit_id}"] = response
        if self.persistence is not None:
            self.persistence.persist_audit(audit)
            self.persistence.persist_evaluation(
                proposal=proposal,
                response=response,
                request_hash=request_hash,
                response_hash=audit.response_hash or hash_payload(response.model_dump(mode="json")),
                snapshot=snapshot,
            )
        return response

    def evaluate_async(self, proposal: ProposalRequest):
        job = self.job_queue.run_now(proposal, self.evaluate)
        if self.persistence is not None:
            self.persistence.persist_job(job)
        return job

    def get_job(self, job_id: str):
        job = self.job_store.get(job_id)
        if job is not None:
            return job
        if self.persistence is not None:
            return self.persistence.get_job(job_id)
        return None

    def get_response(self, proposal_id: str) -> AdvisoryResponse | None:
        response = self._responses.get(proposal_id)
        if response is not None:
            return response
        if self.persistence is not None:
            return self.persistence.get_response(proposal_id)
        return None

    def get_audit(self, audit_id: str) -> AuditRecord | None:
        record = self.audit_logger.get(audit_id)
        if record is not None:
            return record
        if self.persistence is not None:
            return self.persistence.get_audit(audit_id)
        return None

    def get_response_by_audit(self, audit_id: str) -> AdvisoryResponse | None:
        for response in self._responses.values():
            if response.audit_id == audit_id:
                return response
        if self.persistence is not None:
            return self.persistence.get_response_by_audit(audit_id)
        return None

    def get_evaluation_detail(self, audit_id: str):
        if self.persistence is None:
            return None
        return self.persistence.get_evaluation_detail(audit_id)

    def find_responses(
        self,
        *,
        station_id: str | None = None,
        scenario_id: str | None = None,
        limit: int = 20,
    ) -> list[AdvisoryResponse]:
        if self.persistence is not None:
            return self.persistence.find_responses(station_id=station_id, scenario_id=scenario_id, limit=limit)
        responses = list(reversed(list(self._responses.values())))
        if station_id or scenario_id:
            return []
        return responses[: max(1, min(int(limit), 100))]

    def monitoring(self) -> MonitoringSummary:
        return monitoring_summary(self._audit_records())

    def metrics_text(self) -> str:
        summary = self.monitoring()
        verdicts = {key: value for key, value in sorted(summary.verdict_distribution.items())}
        lines = [
            "# HELP advisory_requests_total Total advisory requests observed by audit records.",
            "# TYPE advisory_requests_total counter",
            f"advisory_requests_total {summary.request_count}",
            "# HELP advisory_failures_total Total failed advisory requests observed by audit records.",
            "# TYPE advisory_failures_total counter",
            f"advisory_failures_total {summary.failure_count}",
            "# HELP advisory_ood_rate Fraction of requests blocked or warned as OOD.",
            "# TYPE advisory_ood_rate gauge",
            f"advisory_ood_rate {summary.ood_rate:.6f}",
            "# HELP advisory_high_uncertainty_rate Fraction of requests with high uncertainty.",
            "# TYPE advisory_high_uncertainty_rate gauge",
            f"advisory_high_uncertainty_rate {summary.high_uncertainty_rate:.6f}",
            "# HELP advisory_physics_failure_rate Fraction of requests with physics gate failures.",
            "# TYPE advisory_physics_failure_rate gauge",
            f"advisory_physics_failure_rate {summary.physics_failure_rate:.6f}",
        ]
        for verdict, count in verdicts.items():
            lines.append(f'advisory_verdict_total{{verdict="{verdict}"}} {count}')
        return "\n".join(lines) + "\n"

    def _audit_records(self) -> list[AuditRecord]:
        if self.persistence is not None:
            return self.persistence.list_audits()
        return self.audit_logger.records()

    def _build_persistence(self):
        if not self.settings.database_url:
            return None
        from .persistence import PersistentAdvisoryStore

        return PersistentAdvisoryStore(self.settings.database_url)

    def _build_snapshot_store(self) -> SnapshotStore:
        if self.settings.snapshot_manifest_path is not None:
            return SnapshotStore.from_manifest(self.settings.snapshot_manifest_path, include_demo=True)
        return SnapshotStore.demo()

    def _seed_persistence(self) -> None:
        if self.persistence is None:
            return
        schema = self.feature_builder.schema
        self.persistence.persist_feature_schema(
            schema_hash=schema.schema_hash,
            schema_version=schema.version,
            node_columns=list(schema.node_features),
            edge_columns=list(schema.edge_features),
        )
        for snapshot in self.snapshot_store.list():
            self.persistence.upsert_snapshot(snapshot)
        self.persistence.persist_model_manifest(self.model_registry.active_manifest())


def _unavailable_predictions() -> PredictionSeries:
    return PredictionSeries(
        v_min_pu=[None] * 48,
        v_max_pu=[None] * 48,
        worst_edge_loading_percent=[None] * 48,
        worst_trafo_loading_percent=[None] * 48,
        stress_score=[None] * 48,
    )


def _unavailable_counter_offer(proposal: ProposalRequest) -> CounterOfferPayload:
    original_kwh = float(proposal.requested_energy_kwh)
    return CounterOfferPayload(
        recommended_max_ev_kw_by_time=[0.0] * 48,
        original_kwh=original_kwh,
        served_kwh=0.0,
        deferred_kwh=0.0,
        curtailed_kwh=original_kwh,
        served_fraction=0.0 if original_kwh else 1.0,
        binding_constraints=["scenario_level_evidence_only"],
        energy_conservation_passed=True,
        gate_agreement=False,
        requires_reevaluation=True,
        counter_offer_status="unavailable",
        reason_codes=["station_level_schedule_unavailable"],
    )


def _is_exact_completed_fallback(result: FallbackAdvisoryResult | None) -> bool:
    if result is None:
        return False
    return bool(
        result.status == "complete"
        and result.exact_proposal_match
        and result.all48_complete is True
        and result.solver_status == "solved"
        and result.ac_pf_validation_status == "passed"
        and result.energy_conservation_passed is True
        and len(result.voltage_series) == 48
        and len(result.line_loading_series) == 48
        and len(result.trafo_loading_series) == 48
        and result.input_hash
        and result.artifact_hash
        and result.manifest_hash
    )


def _decision_from_exact_fallback(result: FallbackAdvisoryResult) -> PolicyDecision:
    approved = _is_exact_completed_fallback(result) and result.feasible is True
    return PolicyDecision(
        verdict="OK" if approved else "REJECT",
        reason_codes=_unique(
            [
                *result.reason_codes,
                "validated_opf_ac_pf_fallback" if approved else "validated_physics_rejected_proposal",
            ]
        ),
        binding_constraints=[] if approved else ["opf_ac_pf_constraints"],
    )


def _predictions_from_fallback(result: FallbackAdvisoryResult) -> PredictionSeries:
    return PredictionSeries(
        v_min_pu=list(result.voltage_series),
        v_max_pu=[None] * 48,
        worst_edge_loading_percent=list(result.line_loading_series),
        worst_trafo_loading_percent=list(result.trafo_loading_series),
        stress_score=[
            max(
                0.0,
                (0.95 - float(voltage)) * 100.0 if voltage is not None else 0.0,
                (float(line) - 80.0) / 20.0 if line is not None else 0.0,
                (float(trafo) - 80.0) / 20.0 if trafo is not None else 0.0,
            )
            for voltage, line, trafo in zip(
                result.voltage_series,
                result.line_loading_series,
                result.trafo_loading_series,
                strict=True,
            )
        ],
    )


def _fallback_metadata_from_result(
    result: FallbackAdvisoryResult,
    *,
    state: str | None = None,
) -> FallbackExecutionMetadata:
    return FallbackExecutionMetadata(
        job_id=result.job_id,
        state=state or result.status,
        evidence_kind=result.evidence_kind,
        parent_audit_id=result.parent_audit_id,
        result_audit_id=result.result_audit_id,
        runtime_seconds=result.runtime_seconds,
        result_manifest_hash=result.manifest_hash,
        exact_proposal_match=result.exact_proposal_match,
        reason_codes=list(result.reason_codes),
    )


def _fallback_metadata_from_job(
    job: FallbackJobRecord,
    evidence: FallbackAdvisoryResult | None,
) -> FallbackExecutionMetadata:
    return FallbackExecutionMetadata(
        job_id=job.job_id,
        state=job.state,
        evidence_kind=None if evidence is None else evidence.evidence_kind,
        parent_audit_id=job.parent_audit_id,
        result_audit_id=job.result_audit_id,
        runtime_seconds=job.duration_seconds,
        result_manifest_hash=(
            None if job.fallback_result is None else job.fallback_result.manifest_hash
        ),
        exact_proposal_match=bool(job.fallback_result and job.fallback_result.exact_proposal_match),
        reason_codes=_unique(
            [
                *job.reason_codes,
                *((evidence.reason_codes if evidence is not None else []) or []),
            ]
        ),
    )


def _unique(values: list[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        if value and value not in result:
            result.append(value)
    return result
