from __future__ import annotations

from fastapi.testclient import TestClient

from implementation_root.advisory_service.app import create_app
from implementation_root.advisory_service.demo_fixtures import demo_proposal


def test_app_exposes_pr1_runtime_routes() -> None:
    client = TestClient(create_app())

    assert client.get("/health").status_code == 200
    assert client.get("/v1/models/active").status_code == 200

    response = client.post("/v1/proposals/evaluate", json=demo_proposal().model_dump(mode="json"))
    assert response.status_code == 200
    payload = response.json()
    assert payload["verdict"] in {"OK", "CAUTIOUS", "REJECT"}
    assert len(payload["predictions"]["v_min_pu"]) == 48
    assert payload["audit_id"]

    proposal_response = client.get(f"/v1/proposals/{payload['proposal_id']}")
    assert proposal_response.status_code == 200
    audit_response = client.get(f"/v1/audit/{payload['audit_id']}")
    assert audit_response.status_code == 200


def test_counter_offer_endpoint_returns_same_contract_fields() -> None:
    client = TestClient(create_app())

    response = client.post("/v1/proposals/counter-offer", json=demo_proposal("reject").model_dump(mode="json"))

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["recommended_max_ev_kw_by_time"]) == 48
    assert payload["counter_offer_status"] in {"rule_based", "not_needed", "unavailable"}


def test_invalid_snapshot_request_is_auditable_and_clear() -> None:
    client = TestClient(create_app())
    proposal = demo_proposal().model_copy(update={"snapshot_id": "missing"})

    response = client.post("/v1/proposals/evaluate", json=proposal.model_dump(mode="json"))

    assert response.status_code == 404
    assert response.json()["detail"]["error_code"] == "SNAPSHOT_NOT_FOUND"
    assert response.json()["detail"]["audit_id"]


def test_ev_company_schedule_endpoint_uses_normal_advisory_chain() -> None:
    client = TestClient(create_app())
    proposal = demo_proposal()
    payload = {
        "schema_version": "grid_ev_company_schedule.v1",
        "request_id": "presentation-001",
        "client_id": "ev-company-demo",
        "area_id": proposal.area_id,
        "scenario_id": "presentation-scenario",
        "station_id": proposal.submitted_schedule[0].station_id or "station-demo",
        "snapshot_id": proposal.snapshot_id,
        "node_id": proposal.submitted_schedule[0].node_id,
        "schedule_kw": [step.ev_kw for step in proposal.submitted_schedule],
        "metadata": {"presentation": True},
    }

    response = client.post("/v1/integrations/ev-company/schedules/evaluate", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["proposal_id"] == "ev-company-presentation-001"
    assert body["audit_id"]
    assert body["verdict"] in {"OK", "CAUTIOUS", "REJECT"}
