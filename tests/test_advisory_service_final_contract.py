from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from implementation_root.advisory_service.app import create_app
from implementation_root.advisory_service.config import AdvisorySettings
from implementation_root.advisory_service.demo_fixtures import DEMO_SNAPSHOT_ID, demo_proposal
from implementation_root.advisory_service.schema_registry import SchemaRegistry
from implementation_root.advisory_service.security import contains_local_path


def test_snapshot_and_model_manifest_endpoints_are_dashboard_safe(tmp_path: Path) -> None:
    registry = tmp_path / "registry"
    registry.mkdir()
    manifest = {
        "model_id": "accepted-temporal-demo",
        "adapter_kind": "temporal_checkpoint",
        "acceptance_status": "accepted",
        "artifact_uri": str(tmp_path / "private" / "checkpoint.pt"),
        "artifact_hash": "sha256:demo",
        "metrics": {"balanced_accuracy": 0.99},
        "limitations": ["demo accepted fixture"],
    }
    (registry / "active_model_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    client = TestClient(create_app(settings=AdvisorySettings(model_registry_dir=registry)))

    snapshots = client.get("/v1/snapshots")
    active_manifest = client.get("/v1/models/accepted-temporal-demo/manifest")
    snapshot = client.get(f"/v1/snapshots/{DEMO_SNAPSHOT_ID}", params={"area_id": demo_proposal().area_id})

    assert snapshots.status_code == 200
    assert snapshots.json()["snapshots"][0]["snapshot_id"] == DEMO_SNAPSHOT_ID
    assert snapshot.status_code == 200
    assert active_manifest.status_code == 200
    assert active_manifest.json()["model_id"] == "accepted-temporal-demo"
    assert "artifact_uri" not in active_manifest.json()
    assert contains_local_path(active_manifest.json()) is False


def test_prometheus_metrics_endpoint_tracks_requests() -> None:
    client = TestClient(create_app())

    client.post("/v1/proposals/evaluate", json=demo_proposal("safe").model_dump(mode="json"))
    response = client.get("/v1/monitoring/metrics")

    assert response.status_code == 200
    assert "advisory_requests_total 1" in response.text
    assert "advisory_failures_total 0" in response.text


def test_service_loads_runtime_snapshot_manifest_from_settings(tmp_path: Path) -> None:
    manifest = tmp_path / "runtime_snapshots.json"
    proposal = demo_proposal("safe").model_copy(update={"snapshot_id": "settings-snapshot", "area_id": "settings-area"})
    snapshot_payload = create_app().state.advisory_service.snapshot_store.load(DEMO_SNAPSHOT_ID, demo_proposal().area_id).runtime_input_payload()
    snapshot_payload["snapshot_id"] = "settings-snapshot"
    snapshot_payload["area_id"] = "settings-area"
    manifest.write_text(json.dumps({"runtime_snapshots": [snapshot_payload]}), encoding="utf-8")
    client = TestClient(create_app(settings=AdvisorySettings(snapshot_manifest_path=manifest)))

    response = client.post("/v1/proposals/evaluate", json=proposal.model_dump(mode="json"))

    assert response.status_code == 200
    assert response.json()["provenance"]["snapshot_id"] == "settings-snapshot"


def test_accepted_temporal_checkpoint_can_emit_ok_when_all_gates_pass(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    registry = tmp_path / "registry"
    registry.mkdir()
    artifact = (
        Path(__file__).parents[1]
        / "outputs"
        / "advisory"
        / "model_registry"
        / "edge_temporal_pfnet_20260604_provisional"
        / "edge_temporal_pfnet_best.pt"
    )
    artifact_hash = "sha256:" + hashlib.sha256(artifact.read_bytes()).hexdigest()
    calibration = registry / "calibration.json"
    calibration.write_text(json.dumps({"method": "split_conformal", "voltage_q": 0.001, "loading_q": 0.1}), encoding="utf-8")
    calibration_hash = "sha256:" + hashlib.sha256(calibration.read_bytes()).hexdigest()
    ood = registry / "ood_support.json"
    ood.write_text(json.dumps({"method": "area_held_out_support"}), encoding="utf-8")
    ood_hash = "sha256:" + hashlib.sha256(ood.read_bytes()).hexdigest()
    promotion_report = registry / "promotion_report.md"
    promotion_report.write_text("# Ultimate promotion report\n", encoding="utf-8")
    promotion_report_hash = "sha256:" + hashlib.sha256(promotion_report.read_bytes()).hexdigest()
    (registry / "active_model_manifest.json").write_text(
        json.dumps(
            {
                "model_id": "accepted-temporal-demo",
                "adapter_kind": "temporal_checkpoint",
                "acceptance_status": "accepted",
                "model_role": "primary_pf",
                "promotion_status": "approved",
                "artifact_uri": str(artifact),
                "artifact_hash": artifact_hash,
                "calibration_uri": calibration.name,
                "calibration_hash": calibration_hash,
                "ood_support_uri": ood.name,
                "ood_support_hash": ood_hash,
                "feature_schema_hash": SchemaRegistry.active_schema().schema_hash,
                "metrics": {
                    "false_safe_rate": 0.0,
                    "balanced_accuracy": 1.0,
                    "macro_f1": 1.0,
                    "near_f1": 1.0,
                    "violation_recall": 1.0,
                    "binary_safe_non_safe_accuracy": 1.0,
                },
                "calibration": {
                    "method": "split_conformal",
                    "uq_method": "split_conformal",
                    "ood_method": "area_held_out_support",
                    "voltage_q": 0.001,
                    "loading_q": 0.1,
                },
                "split_integrity": {"strategy": "area_held_out", "passed": True, "leakage_detected": False},
                "model_tier": "ultimate",
                "promotion_report_uri": promotion_report.name,
                "promotion_report_hash": promotion_report_hash,
                "opf_fallback_validation": {"passed": True, "case_count": 1},
                "source_kind": "surrogate",
            }
        ),
        encoding="utf-8",
    )
    client = TestClient(create_app(settings=AdvisorySettings(model_registry_dir=registry)))

    proposal = demo_proposal("safe").model_copy(update={"metadata": {}})
    response = client.post("/v1/proposals/evaluate", json=proposal.model_dump(mode="json"))

    assert response.status_code == 200
    payload = response.json()
    assert payload["model_status"] == "checkpoint_approved"
    assert payload["verdict"] == "OK"
    assert payload["gates"]["policy"]["status"] == "pass"
