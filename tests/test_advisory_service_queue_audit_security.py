from __future__ import annotations

from fastapi.testclient import TestClient

from implementation_root.advisory_service.app import create_app
from implementation_root.advisory_service.client import AdvisoryClient
from implementation_root.advisory_service.config import AdvisorySettings
from implementation_root.advisory_service.demo_fixtures import demo_proposal


def test_sync_and_async_evaluation_share_pipeline() -> None:
    client = TestClient(create_app())
    proposal = demo_proposal("cautious")

    sync_payload = client.post("/v1/proposals/evaluate", json=proposal.model_dump(mode="json")).json()
    async_payload = client.post("/v1/proposals/evaluate-async", json=proposal.model_dump(mode="json")).json()
    job_payload = client.get(f"/v1/jobs/{async_payload['job_id']}").json()

    assert job_payload["state"] == "COMPLETE"
    assert job_payload["response"]["verdict"] == sync_payload["verdict"]
    assert job_payload["response"]["predictions"] == sync_payload["predictions"]


def test_missing_api_key_rejected_when_security_enabled() -> None:
    client = TestClient(create_app(settings=AdvisorySettings(api_key="secret")))

    response = client.post("/v1/proposals/evaluate", json=demo_proposal().model_dump(mode="json"))

    assert response.status_code == 401


def test_ev_side_style_client_submits_and_parses_response() -> None:
    app = create_app()
    client = AdvisoryClient(base_url="http://testserver", transport=TestClient(app))

    response = client.evaluate(demo_proposal())

    assert response.verdict in {"OK", "CAUTIOUS", "REJECT"}
    assert response.counter_offer.recommended_max_ev_kw_by_time
    assert response.audit_id
