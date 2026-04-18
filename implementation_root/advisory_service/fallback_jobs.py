from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .audit_log import hash_payload
from .config import AdvisorySettings
from .schemas import FallbackAdvisoryResult, FallbackJobRecord, ProposalRequest, utc_now
from .security import redact_payload


EnqueueCallable = Callable[[str, dict[str, Any]], None]


class FallbackJobCoordinator:
    """Creates and restores deduplicated OPF/AC-PF fallback jobs.

    The API process owns job admission and persistence. Heavy solver execution
    is delegated to RQ in Docker; tests and local tools may inject an enqueue
    callable without needing Redis.
    """

    def __init__(
        self,
        *,
        settings: AdvisorySettings,
        persistence: Any | None = None,
        enqueue_func: EnqueueCallable | None = None,
    ) -> None:
        self.settings = settings
        self.persistence = persistence
        self.enqueue_func = enqueue_func
        self._jobs: dict[str, FallbackJobRecord] = {}
        self._by_hash: dict[str, str] = {}
        self._lock = threading.RLock()
        self.output_root = Path(settings.fallback_output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self._restore_disk_jobs()

    @staticmethod
    def proposal_hash(proposal: ProposalRequest) -> str:
        return hash_payload(proposal.model_dump(mode="json"))

    def submit(
        self,
        proposal: ProposalRequest,
        *,
        parent_audit_id: str | None = None,
        trigger_reason_codes: list[str] | None = None,
    ) -> FallbackJobRecord:
        proposal_hash = self.proposal_hash(proposal)
        existing = self.find_by_hash(proposal_hash)
        if existing is not None and existing.state in {"queued", "running", "complete"}:
            return existing.model_copy(update={"deduplicated": True})

        station_id = _proposal_station_id(proposal)
        scenario_id = _optional_str(
            proposal.metadata.get("scenario_id") or proposal.metadata.get("requested_scenario_id")
        )
        now = utc_now()
        job = FallbackJobRecord(
            job_id=f"fallback-{uuid.uuid4().hex[:16]}",
            proposal_id=proposal.proposal_id,
            proposal_hash=proposal_hash,
            state="queued" if self.settings.fallback_queue_enabled else "failed",
            states=["queued"] if self.settings.fallback_queue_enabled else ["failed"],
            station_id=station_id,
            scenario_id=scenario_id,
            parent_audit_id=parent_audit_id,
            engine="all48_radial_branch_flow_socp",
            queue_backend=self.settings.queue_backend,
            request=redact_payload(proposal.model_dump(mode="json")),
            reason_codes=list(trigger_reason_codes or [])
            + ([] if self.settings.fallback_queue_enabled else ["fallback_queue_unavailable"]),
            error=None if self.settings.fallback_queue_enabled else "Fallback queue is disabled.",
            events=[
                {
                    "state": "queued" if self.settings.fallback_queue_enabled else "failed",
                    "timestamp": now.isoformat(),
                }
            ],
            created_at=now,
            updated_at=now,
        )
        self._save(job)
        if not self.settings.fallback_queue_enabled:
            return job
        try:
            self._enqueue(job.job_id, proposal.model_dump(mode="json"))
        except Exception as exc:
            job = self.transition(
                job.job_id,
                "failed",
                error=f"queue_unavailable: {type(exc).__name__}: {exc}",
                reason_codes=[*job.reason_codes, "fallback_queue_unavailable"],
            )
        return job

    def get(self, job_id: str) -> FallbackJobRecord | None:
        if self.persistence is not None:
            persisted = self.persistence.get_fallback_job(job_id)
            if persisted is not None:
                persisted = self._reconcile_rq_state(persisted)
                with self._lock:
                    self._jobs[job_id] = persisted
                    self._by_hash[persisted.proposal_hash] = job_id
                return persisted
        with self._lock:
            return self._jobs.get(job_id)

    def find_by_hash(self, proposal_hash: str) -> FallbackJobRecord | None:
        if self.persistence is not None:
            persisted = self.persistence.find_fallback_job_by_hash(proposal_hash)
            if persisted is not None:
                return persisted
        with self._lock:
            job_id = self._by_hash.get(proposal_hash)
            return self._jobs.get(job_id) if job_id else None

    def result_for_proposal(self, proposal: ProposalRequest) -> FallbackAdvisoryResult | None:
        job = self.find_by_hash(self.proposal_hash(proposal))
        if job is None or job.state != "complete" or job.fallback_result is None:
            return None
        return job.fallback_result

    def transition(
        self,
        job_id: str,
        state: str,
        *,
        error: str | None = None,
        reason_codes: list[str] | None = None,
        result: dict[str, Any] | None = None,
        fallback_result: FallbackAdvisoryResult | None = None,
        result_audit_id: str | None = None,
        duration_seconds: float | None = None,
    ) -> FallbackJobRecord:
        job = self.get(job_id)
        if job is None:
            raise KeyError(job_id)
        now = utc_now()
        states = [*job.states]
        if not states or states[-1] != state:
            states.append(state)
        events = [*job.events, {"state": state, "timestamp": now.isoformat()}]
        updated = job.model_copy(
            update={
                "state": state,
                "states": states,
                "updated_at": now,
                "events": events,
                "error": error,
                "reason_codes": list(reason_codes if reason_codes is not None else job.reason_codes),
                "result": redact_payload(result if result is not None else job.result),
                "fallback_result": fallback_result if fallback_result is not None else job.fallback_result,
                "result_audit_id": result_audit_id if result_audit_id is not None else job.result_audit_id,
                "duration_seconds": duration_seconds if duration_seconds is not None else job.duration_seconds,
            }
        )
        self._save(updated)
        return updated

    def attach_parent_audit(self, job_id: str, audit_id: str) -> FallbackJobRecord:
        job = self.get(job_id)
        if job is None:
            raise KeyError(job_id)
        updated = job.model_copy(update={"parent_audit_id": audit_id, "updated_at": utc_now()})
        self._save(updated)
        return updated

    def record_event(self, job_id: str, event: dict[str, Any]) -> FallbackJobRecord:
        job = self.get(job_id)
        if job is None:
            raise KeyError(job_id)
        now = utc_now()
        updated = job.model_copy(
            update={
                "events": [
                    *job.events,
                    {
                        "state": job.state,
                        "timestamp": now.isoformat(),
                        **redact_payload(event),
                    },
                ],
                "updated_at": now,
            }
        )
        self._save(updated)
        return updated

    def cancel(self, job_id: str) -> FallbackJobRecord | None:
        job = self.get(job_id)
        if job is None:
            return None
        if job.state in {"complete", "failed", "cancelled"}:
            return job
        if self.settings.queue_backend == "rq":
            try:
                from redis import Redis
                from rq.job import Job

                connection = Redis.from_url(self.settings.redis_url)
                rq_job = Job.fetch(job_id, connection=connection)
                rq_job.cancel()
            except Exception:
                # State remains fail-closed even when the backend is already gone.
                pass
        return self.transition(job_id, "cancelled", reason_codes=[*job.reason_codes, "fallback_job_cancelled"])

    def _enqueue(self, job_id: str, proposal_payload: dict[str, Any]) -> None:
        if self.enqueue_func is not None:
            self.enqueue_func(job_id, proposal_payload)
            return
        if self.settings.queue_backend == "rq":
            from redis import Redis
            from rq import Queue

            connection = Redis.from_url(self.settings.redis_url)
            queue = Queue("opf-fallback", connection=connection, default_timeout=self.settings.fallback_job_timeout_seconds)
            queue.enqueue(
                "implementation_root.advisory_service.opf_worker.run_fallback_job",
                job_id,
                proposal_payload,
                job_id=job_id,
                job_timeout=self.settings.fallback_job_timeout_seconds,
                result_ttl=86400,
                failure_ttl=604800,
            )
            return

        from .opf_worker import run_fallback_job

        thread = threading.Thread(
            target=run_fallback_job,
            args=(job_id, proposal_payload),
            daemon=True,
            name=f"opf-fallback-{job_id}",
        )
        thread.start()

    def _reconcile_rq_state(self, job: FallbackJobRecord) -> FallbackJobRecord:
        """Fail closed when RQ failed before the worker callable could update persistence."""
        if self.settings.queue_backend != "rq" or job.state not in {"queued", "running"}:
            return job
        try:
            from redis import Redis
            from rq.job import Job

            connection = Redis.from_url(self.settings.redis_url)
            rq_job = Job.fetch(job.job_id, connection=connection)
            status = rq_job.get_status(refresh=True)
            status_value = getattr(status, "value", str(status)).lower()
            if status_value != "failed":
                return job
            detail = next(
                (line.strip() for line in reversed((rq_job.exc_info or "").splitlines()) if line.strip()),
                "RQ worker failed before recording a result.",
            )
            now = utc_now()
            updated = job.model_copy(
                update={
                    "state": "failed",
                    "states": [*job.states, "failed"] if job.states[-1:] != ["failed"] else job.states,
                    "updated_at": now,
                    "events": [
                        *job.events,
                        {
                            "state": "failed",
                            "timestamp": now.isoformat(),
                            "phase": "rq_failure_reconciled",
                        },
                    ],
                    "error": f"rq_worker_failed: {detail}",
                    "reason_codes": [*job.reason_codes, "fallback_worker_failed"],
                }
            )
            self._save(updated)
            return updated
        except Exception:
            return job

    def _save(self, job: FallbackJobRecord) -> None:
        with self._lock:
            self._jobs[job.job_id] = job
            self._by_hash[job.proposal_hash] = job.job_id
        if self.persistence is not None:
            self.persistence.persist_fallback_job(job)
        job_root = self.output_root / job.job_id
        job_root.mkdir(parents=True, exist_ok=True)
        (job_root / "job.json").write_text(
            json.dumps(job.model_dump(mode="json"), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _restore_disk_jobs(self) -> None:
        for path in sorted(self.output_root.glob("fallback-*/job.json")):
            try:
                job = FallbackJobRecord.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            self._jobs[job.job_id] = job
            self._by_hash[job.proposal_hash] = job.job_id


def _proposal_station_id(proposal: ProposalRequest) -> str | None:
    metadata_station = proposal.metadata.get("station_id")
    if metadata_station:
        return str(metadata_station)
    for step in sorted(proposal.submitted_schedule, key=lambda item: item.step):
        if step.station_id:
            return str(step.station_id)
    return None


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)
