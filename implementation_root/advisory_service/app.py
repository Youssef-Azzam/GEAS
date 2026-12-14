from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from .config import AdvisorySettings
from .schemas import (
    AdvisoryResponse,
    CounterOfferPayload,
    EvCompanyScheduleRequest,
    EvaluationDetailResponse,
    FallbackAdvisoryResult,
    FallbackJobRecord,
    JobRecord,
    ProposalRequest,
    SnapshotListResponse,
    SnapshotSummary,
)
from .security import install_security
from .service import AdvisoryService
from .snapshot_store import SnapshotNotFoundError


def create_app(*, settings: AdvisorySettings | None = None, service: AdvisoryService | None = None) -> FastAPI:
    settings = settings or AdvisorySettings()
    service = service or AdvisoryService(settings=settings)
    app = FastAPI(title="Runtime Grid EV Advisory API", version=settings.service_version)
    app.state.advisory_service = service
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allow_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "X-API-Key"],
    )
    install_security(app, settings)

    @app.get("/health")
    def health() -> dict:
        return service.health()

    @app.get("/v1/models/active")
    def active_model():
        return service.active_model()

    @app.get("/v1/models/{model_id}/manifest")
    def model_manifest(model_id: str):
        manifest = service.model_manifest(model_id)
        if manifest is None:
            raise HTTPException(status_code=404, detail={"error_code": "MODEL_MANIFEST_NOT_FOUND"})
        return manifest

    @app.get("/v1/snapshots", response_model=SnapshotListResponse)
    def list_snapshots() -> SnapshotListResponse:
        return service.list_snapshots()

    @app.get("/v1/snapshots/{snapshot_id}", response_model=SnapshotSummary)
    def snapshot_summary(snapshot_id: str, area_id: str | None = None) -> SnapshotSummary:
        snapshot = service.snapshot_summary(snapshot_id, area_id)
        if snapshot is None:
            raise HTTPException(status_code=404, detail={"error_code": "SNAPSHOT_NOT_FOUND", "snapshot_id": snapshot_id})
        return snapshot

    @app.post("/v1/proposals/evaluate", response_model=AdvisoryResponse)
    def evaluate(proposal: ProposalRequest) -> AdvisoryResponse:
        try:
            return service.evaluate(proposal)
        except SnapshotNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail={"error_code": exc.error_code, "snapshot_id": exc.snapshot_id, "audit_id": getattr(exc, "audit_id", None)},
            ) from exc

    @app.post("/v1/integrations/ev-company/schedules/evaluate", response_model=AdvisoryResponse)
    def evaluate_ev_company_schedule(request_payload: EvCompanyScheduleRequest) -> AdvisoryResponse:
        """Accept a compact EV-company JSON schedule and run the normal advisory chain."""

        proposal = request_payload.to_proposal()
        try:
            return service.evaluate(proposal)
        except SnapshotNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail={"error_code": exc.error_code, "snapshot_id": exc.snapshot_id, "audit_id": getattr(exc, "audit_id", None)},
            ) from exc

    @app.post("/v1/proposals/counter-offer", response_model=CounterOfferPayload)
    def counter_offer(proposal: ProposalRequest) -> CounterOfferPayload:
        try:
            return service.counter_offer(proposal)
        except SnapshotNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail={"error_code": exc.error_code, "snapshot_id": exc.snapshot_id, "audit_id": getattr(exc, "audit_id", None)},
            ) from exc

    @app.post("/v1/fallback/evaluate", response_model=FallbackAdvisoryResult)
    def fallback_evaluate(proposal: ProposalRequest) -> FallbackAdvisoryResult:
        return service.fallback_evaluate(proposal)

    @app.post("/v1/fallback/jobs", response_model=FallbackJobRecord, status_code=202)
    def submit_fallback_job(proposal: ProposalRequest) -> FallbackJobRecord:
        return service.submit_fallback_job(proposal)

    @app.get("/v1/fallback/jobs/{job_id}", response_model=FallbackJobRecord)
    def get_fallback_job(job_id: str) -> FallbackJobRecord:
        job = service.get_fallback_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail={"error_code": "FALLBACK_JOB_NOT_FOUND"})
        return job

    @app.post("/v1/fallback/jobs/{job_id}/cancel", response_model=FallbackJobRecord)
    def cancel_fallback_job(job_id: str) -> FallbackJobRecord:
        job = service.cancel_fallback_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail={"error_code": "FALLBACK_JOB_NOT_FOUND"})
        return job

    @app.get("/v1/proposals/{proposal_id}", response_model=AdvisoryResponse)
    def get_proposal(proposal_id: str) -> AdvisoryResponse:
        response = service.get_response(proposal_id)
        if response is None:
            raise HTTPException(status_code=404, detail={"error_code": "PROPOSAL_NOT_FOUND"})
        return response

    @app.get("/v1/audit/{audit_id}")
    def get_audit(audit_id: str):
        record = service.get_audit(audit_id)
        if record is None:
            raise HTTPException(status_code=404, detail={"error_code": "AUDIT_NOT_FOUND"})
        return record

    @app.get("/v1/evaluations/{audit_id}", response_model=AdvisoryResponse)
    def get_evaluation_by_audit(audit_id: str) -> AdvisoryResponse:
        response = service.get_response_by_audit(audit_id)
        if response is None:
            raise HTTPException(status_code=404, detail={"error_code": "EVALUATION_NOT_FOUND"})
        return response

    @app.get("/v1/evaluations/{audit_id}/detail", response_model=EvaluationDetailResponse)
    def get_evaluation_detail(audit_id: str) -> EvaluationDetailResponse:
        detail = service.get_evaluation_detail(audit_id)
        if detail is None:
            raise HTTPException(status_code=404, detail={"error_code": "EVALUATION_DETAIL_NOT_FOUND"})
        return detail

    @app.get("/v1/evaluations")
    def find_evaluations(station_id: str | None = None, scenario_id: str | None = None, limit: int = 20):
        responses = service.find_responses(station_id=station_id, scenario_id=scenario_id, limit=limit)
        return {
            "count": len(responses),
            "station_id": station_id,
            "scenario_id": scenario_id,
            "results": responses,
        }

    @app.post("/v1/proposals/evaluate-async", response_model=JobRecord)
    def evaluate_async(proposal: ProposalRequest) -> JobRecord:
        return service.evaluate_async(proposal)

    @app.get("/v1/jobs/{job_id}", response_model=JobRecord)
    def get_job(job_id: str) -> JobRecord:
        job = service.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail={"error_code": "JOB_NOT_FOUND"})
        return job

    @app.post("/v1/jobs/{job_id}/cancel", response_model=JobRecord)
    def cancel_job(job_id: str) -> JobRecord:
        job = service.job_store.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail={"error_code": "JOB_NOT_FOUND"})
        return service.job_store.cancel(job_id)

    @app.get("/v1/monitoring/summary")
    def monitoring_summary():
        return service.monitoring()

    @app.get("/v1/monitoring/metrics", response_class=PlainTextResponse)
    def monitoring_metrics() -> str:
        return service.metrics_text()

    return app
