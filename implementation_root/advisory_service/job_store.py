from __future__ import annotations

import json
import uuid
from pathlib import Path

from .schemas import AdvisoryResponse, JobRecord, JobState, utc_now


class JobStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._jobs: dict[str, JobRecord] = {}
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def create(self, proposal_id: str) -> JobRecord:
        job = JobRecord(job_id=f"job-{uuid.uuid4().hex[:16]}", proposal_id=proposal_id, state="RECEIVED", states=["RECEIVED"])
        self._jobs[job.job_id] = job
        self._persist()
        return job

    def transition(self, job_id: str, state: JobState) -> JobRecord:
        job = self._jobs[job_id]
        job.state = state
        job.states.append(state)
        job.updated_at = utc_now()
        self._persist()
        return job

    def complete(self, job_id: str, response: AdvisoryResponse) -> JobRecord:
        job = self.transition(job_id, "COMPLETE")
        job.response = response
        job.audit_id = response.audit_id
        self._persist()
        return job

    def fail(self, job_id: str, error: str, audit_id: str | None = None) -> JobRecord:
        job = self.transition(job_id, "FAILED")
        job.error = error
        job.audit_id = audit_id
        self._persist()
        return job

    def cancel(self, job_id: str) -> JobRecord:
        return self.transition(job_id, "CANCELLED")

    def get(self, job_id: str) -> JobRecord | None:
        return self._jobs.get(job_id)

    def _persist(self) -> None:
        if self.path is None:
            return
        payload = [job.model_dump(mode="json") for job in self._jobs.values()]
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
