from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from .config import AdvisorySettings
from .fallback_jobs import FallbackJobCoordinator
from .opf_adapter import OpfAdapterError, OpfProposalAdapter
from .persistence.repositories import PersistentAdvisoryStore
from .schemas import ProposalRequest
from .service import AdvisoryService


def worker_settings_from_env() -> AdvisorySettings:
    return AdvisorySettings(
        database_url=os.getenv("ADVISORY_DATABASE_URL"),
        queue_backend=os.getenv("ADVISORY_QUEUE_BACKEND", "rq"),
        redis_url=os.getenv("ADVISORY_REDIS_URL", "redis://redis:6379/0"),
        fallback_queue_enabled=True,
        fallback_output_root=Path(os.getenv("ADVISORY_FALLBACK_OUTPUT_ROOT", "outputs/advisory/fallback_jobs")),
        fallback_policy_path=_path_from_env("ADVISORY_FALLBACK_POLICY_PATH"),
        fallback_solver_timeout_seconds=int(os.getenv("ADVISORY_FALLBACK_SOLVER_TIMEOUT_SECONDS", "120")),
        fallback_job_timeout_seconds=int(os.getenv("ADVISORY_FALLBACK_JOB_TIMEOUT_SECONDS", "300")),
        snapshot_manifest_path=_path_from_env("ADVISORY_SNAPSHOT_MANIFEST_PATH"),
        model_registry_dir=_path_from_env("ADVISORY_MODEL_REGISTRY_DIR"),
        opf_overlay_manifest_path=_path_from_env("ADVISORY_OPF_OVERLAY_MANIFEST_PATH"),
        audit_log_path=_path_from_env("ADVISORY_AUDIT_LOG_PATH"),
    )


def run_fallback_job(job_id: str, proposal_payload: dict[str, Any]) -> dict[str, Any]:
    settings = worker_settings_from_env()
    persistence = PersistentAdvisoryStore(settings.database_url) if settings.database_url else None
    coordinator = FallbackJobCoordinator(settings=settings, persistence=persistence)
    proposal = ProposalRequest.model_validate(proposal_payload)
    started = time.perf_counter()
    job = coordinator.get(job_id)
    if job is None:
        raise KeyError(f"Unknown fallback job {job_id}")
    if job.state == "cancelled":
        return job.model_dump(mode="json")
    coordinator.transition(job_id, "running", reason_codes=[*job.reason_codes, "fallback_worker_started"])
    try:
        result = OpfProposalAdapter(settings).run(
            job_id,
            proposal,
            progress_callback=lambda phase: coordinator.record_event(job_id, {"phase": phase}),
        )
        if result.status != "complete":
            failed = coordinator.transition(
                job_id,
                "failed",
                result=result.model_dump(mode="json"),
                fallback_result=result,
                reason_codes=[*job.reason_codes, *result.reason_codes],
                duration_seconds=time.perf_counter() - started,
                error=result.message,
            )
            return failed.model_dump(mode="json")
        refreshed_job = coordinator.get(job_id) or job
        service = AdvisoryService(settings=settings, fallback_job_coordinator=coordinator)
        response = service.finalize_fallback_result(
            proposal,
            result,
            parent_audit_id=refreshed_job.parent_audit_id,
        )
        result = result.model_copy(
            update={
                "parent_audit_id": refreshed_job.parent_audit_id,
                "result_audit_id": response.audit_id,
            }
        )
        completed = coordinator.transition(
            job_id,
            "complete",
            result=result.model_dump(mode="json"),
            fallback_result=result,
            result_audit_id=response.audit_id,
            duration_seconds=time.perf_counter() - started,
            reason_codes=[*job.reason_codes, *result.reason_codes, "fallback_worker_complete"],
        )
        return completed.model_dump(mode="json")
    except OpfAdapterError as exc:
        failed = coordinator.transition(
            job_id,
            "failed",
            error=str(exc),
            duration_seconds=time.perf_counter() - started,
            reason_codes=[*job.reason_codes, exc.reason_code],
        )
        return failed.model_dump(mode="json")
    except Exception as exc:
        failed = coordinator.transition(
            job_id,
            "failed",
            error=f"{type(exc).__name__}: {exc}",
            duration_seconds=time.perf_counter() - started,
            reason_codes=[*job.reason_codes, "fallback_worker_failed"],
        )
        return failed.model_dump(mode="json")


def _path_from_env(name: str) -> Path | None:
    value = os.getenv(name)
    return None if not value else Path(value)
