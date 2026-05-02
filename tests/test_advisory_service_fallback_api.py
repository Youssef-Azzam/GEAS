from __future__ import annotations

from fastapi.testclient import TestClient

from implementation_root.advisory_service.app import create_app
from implementation_root.advisory_service.config import AdvisorySettings
from implementation_root.advisory_service.demo_fixtures import demo_proposal
from implementation_root.advisory_service.fallback_jobs import FallbackJobCoordinator
from implementation_root.advisory_service.service import AdvisoryService


def test_fallback_job_api_returns_202_get_and_cancel(tmp_path) -> None:
    settings = AdvisorySettings(fallback_queue_enabled=True, fallback_output_root=tmp_path)
    coordinator = FallbackJobCoordinator(settings=settings, enqueue_func=lambda *_args: None)
    service = AdvisoryService(settings=settings, fallback_job_coordinator=coordinator)
    client = TestClient(create_app(settings=settings, service=service))
    proposal = demo_proposal("safe")

    created = client.post("/v1/fallback/jobs", json=proposal.model_dump(mode="json"))

    assert created.status_code == 202
    job = created.json()
    assert job["job_type"] == "opf_ac_pf_fallback"
    assert job["state"] == "queued"
    assert client.get(f"/v1/fallback/jobs/{job['job_id']}").status_code == 200

    cancelled = client.post(f"/v1/fallback/jobs/{job['job_id']}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["state"] == "cancelled"


def test_unknown_fallback_job_returns_404() -> None:
    client = TestClient(create_app())

    assert client.get("/v1/fallback/jobs/missing").status_code == 404
    assert client.post("/v1/fallback/jobs/missing/cancel").status_code == 404
