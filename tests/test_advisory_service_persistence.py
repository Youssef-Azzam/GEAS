from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import inspect

from implementation_root.advisory_service.app import create_app
from implementation_root.advisory_service.config import AdvisorySettings
from implementation_root.advisory_service.demo_fixtures import demo_proposal
from implementation_root.advisory_service.service import AdvisoryService


def test_sqlite_persistence_survives_service_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "advisory.sqlite3"
    settings = AdvisorySettings(database_url=f"sqlite:///{db_path}")

    first = AdvisoryService(settings=settings)
    response = first.evaluate(demo_proposal("safe"))

    second = AdvisoryService(settings=settings)
    restored_response = second.get_response(response.proposal_id)
    restored_audit = second.get_audit(response.audit_id)

    assert restored_response is not None
    assert restored_response.audit_id == response.audit_id
    assert restored_response.predictions == response.predictions
    assert restored_audit is not None
    assert restored_audit.response_hash


def test_persistence_schema_can_be_initialized_on_empty_sqlite(tmp_path: Path) -> None:
    db_path = tmp_path / "empty.sqlite3"

    service = AdvisoryService(settings=AdvisorySettings(database_url=f"sqlite:///{db_path}"))

    assert service.persistence is not None
    assert service.persistence.table_names() >= {
        "proposals",
        "evaluations",
        "audit_records",
        "jobs",
        "snapshots",
        "model_manifests",
    }


def test_app_uses_persistent_store_when_database_url_is_configured(tmp_path: Path) -> None:
    db_path = tmp_path / "api.sqlite3"
    settings = AdvisorySettings(database_url=f"sqlite:///{db_path}")
    app = create_app(settings=settings)

    response = app.state.advisory_service.evaluate(demo_proposal("cautious"))
    restarted = create_app(settings=settings)

    assert restarted.state.advisory_service.get_response(response.proposal_id) is not None


def test_exact_station_scenario_lookup_is_indexed_newest_first_and_append_only(tmp_path: Path) -> None:
    db_path = tmp_path / "lookup.sqlite3"
    service = AdvisoryService(settings=AdvisorySettings(database_url=f"sqlite:///{db_path}"))
    proposal = demo_proposal("safe").model_copy(
        update={
            "metadata": {"station_id": "station-137778", "scenario_id": "scenario-golden"},
            "submitted_schedule": [
                step.model_copy(update={"station_id": "station-137778"})
                for step in demo_proposal("safe").submitted_schedule
            ],
        }
    )

    first = service.evaluate(proposal)
    second = service.evaluate(proposal)
    matches = service.find_responses(station_id="station-137778", scenario_id="scenario-golden", limit=10)

    assert [item.audit_id for item in matches] == [second.audit_id, first.audit_id]
    assert len(matches) == 2
    inspector = inspect(service.persistence.database.engine)
    indexed_columns = {
        column
        for index in inspector.get_indexes("evaluations")
        for column in index.get("column_names") or []
    }
    assert {"station_id", "scenario_id", "snapshot_id", "promotion_status"} <= indexed_columns


def test_evaluation_detail_endpoint_returns_redacted_persisted_payload(tmp_path: Path) -> None:
    db_path = tmp_path / "detail.sqlite3"
    settings = AdvisorySettings(database_url=f"sqlite:///{db_path}")
    client = TestClient(create_app(settings=settings))
    proposal = demo_proposal("safe").model_copy(
        update={
            "metadata": {
                "station_id": "station-137778",
                "scenario_id": "scenario-golden",
                "api_key": "super-secret",
                "local_path": r"A:\private\checkpoint.pt",
            }
        }
    )

    evaluated = client.post("/v1/proposals/evaluate", json=proposal.model_dump(mode="json")).json()
    restarted = TestClient(create_app(settings=settings))
    response = restarted.get(f"/v1/evaluations/{evaluated['audit_id']}/detail")

    assert response.status_code == 200
    detail = response.json()
    assert detail["audit_id"] == evaluated["audit_id"]
    assert detail["station_id"] == "station-137778"
    assert detail["scenario_id"] == "scenario-golden"
    assert detail["request"]["metadata"]["api_key"] == "[REDACTED]"
    assert detail["request"]["metadata"]["local_path"] == "[REDACTED]"
    assert detail["gates"]
    assert detail["provenance"]
