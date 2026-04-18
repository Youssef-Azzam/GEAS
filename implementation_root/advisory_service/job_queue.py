from __future__ import annotations

from .job_store import JobStore
from .schemas import JobRecord, ProposalRequest


class InProcessJobQueue:
    def __init__(self, job_store: JobStore) -> None:
        self.job_store = job_store

    def run_now(self, proposal: ProposalRequest, evaluate_callable) -> JobRecord:
        job = self.job_store.create(proposal.proposal_id)
        try:
            for state in (
                "VALIDATING",
                "SNAPSHOT_LOADING",
                "FEATURE_BUILDING",
                "INFERENCING",
                "GATING",
                "COUNTER_OFFERING",
                "AUDITING",
            ):
                self.job_store.transition(job.job_id, state)
            response = evaluate_callable(proposal)
            return self.job_store.complete(job.job_id, response)
        except Exception as exc:
            return self.job_store.fail(job.job_id, str(exc), getattr(exc, "audit_id", None))
