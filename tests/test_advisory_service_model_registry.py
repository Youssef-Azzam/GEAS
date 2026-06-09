from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pytest

from implementation_root.advisory_service.demo_fixtures import DEMO_AREA_ID, DEMO_SNAPSHOT_ID, demo_proposal
from implementation_root.advisory_service.feature_builder import FeatureBuilder
from implementation_root.advisory_service.model_promotion import PromotionPolicy, validate_model_promotion
from implementation_root.advisory_service.model_registry import ModelRegistry
from implementation_root.advisory_service.snapshot_store import SnapshotStore
from implementation_root.advisory_service.surrogate_adapters import MockSurrogateAdapter, StaticCheckpointAdapter


def _bundle():
    snapshot = SnapshotStore.demo().load(DEMO_SNAPSHOT_ID, DEMO_AREA_ID)
    return snapshot, FeatureBuilder().build(snapshot, demo_proposal())


def _sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _checkpoint_manifest(
    tmp_path: Path,
    *,
    false_safe_rate: float = 0.30116345603662026,
    model_role: str = "primary_pf",
    adapter_kind: str = "temporal_checkpoint",
    model_tier: str = "best_start",
) -> dict:
    artifact = tmp_path / "checkpoint.pt"
    calibration = tmp_path / "calibration.json"
    ood = tmp_path / "ood_support.json"
    artifact.write_bytes(b"checkpoint-bytes")
    calibration.write_text(json.dumps({"method": "split_conformal", "voltage_q": 0.01, "loading_q": 2.0}), encoding="utf-8")
    ood.write_text(json.dumps({"method": "area_held_out_support", "area_count": 3772}), encoding="utf-8")
    manifest = {
        "model_id": "edge-temporal-pfnet",
        "adapter_kind": adapter_kind,
        "model_role": model_role,
        "promotion_status": "candidate",
        "acceptance_status": "unaccepted",
        "artifact_uri": artifact.name,
        "artifact_hash": _sha256(artifact),
        "calibration_uri": calibration.name,
        "calibration_hash": _sha256(calibration),
        "ood_support_uri": ood.name,
        "ood_support_hash": _sha256(ood),
        "metrics": {
            "false_safe_rate": false_safe_rate,
            "balanced_accuracy": 0.6513971699654477,
            "macro_f1": 0.75,
            "near_f1": 0.60,
            "violation_recall": 0.95,
            "binary_safe_non_safe_accuracy": 0.96,
        },
        "calibration": {"method": "split_conformal", "uq_method": "split_conformal", "ood_method": "area_held_out_support"},
        "split_integrity": {"strategy": "area_held_out", "leakage_detected": False, "passed": True},
        "model_tier": model_tier,
        "source_kind": "surrogate",
        "false_safe_threshold": 0.35,
    }
    if model_tier == "ultimate":
        report = tmp_path / "promotion_report.md"
        report.write_text("# Ultimate promotion report\n", encoding="utf-8")
        manifest.update(
            {
                "promotion_report_uri": report.name,
                "promotion_report_hash": _sha256(report),
                "opf_fallback_validation": {"passed": True, "case_count": 12},
            }
        )
    return manifest


def test_mock_and_checkpoint_adapters_share_prediction_shape(tmp_path: Path) -> None:
    snapshot, bundle = _bundle()
    manifest = tmp_path / "active_model_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "model_id": "static-fixture",
                "adapter_kind": "static_checkpoint",
                "acceptance_status": "unaccepted",
                "feature_schema_hash": bundle.feature_schema_hash,
            }
        ),
        encoding="utf-8",
    )

    mock = MockSurrogateAdapter().predict(demo_proposal(), snapshot, bundle)
    checkpoint = StaticCheckpointAdapter(ModelRegistry(tmp_path).active_manifest()).predict(demo_proposal(), snapshot, bundle)

    assert checkpoint.predictions.model_dump().keys() == mock.predictions.model_dump().keys()
    assert len(checkpoint.predictions.v_min_pu) == 48
    assert checkpoint.model_status == "checkpoint_failed"


def test_unaccepted_checkpoint_cannot_produce_confident_ok(tmp_path: Path) -> None:
    snapshot, bundle = _bundle()
    manifest = tmp_path / "active_model_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "model_id": "weak-checkpoint",
                "adapter_kind": "temporal_checkpoint",
                "acceptance_status": "unaccepted",
                "feature_schema_hash": bundle.feature_schema_hash,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="checkpoint_not_runnable"):
        ModelRegistry(tmp_path).adapter().predict(demo_proposal(), snapshot, bundle)


def test_accepted_checkpoint_missing_artifact_fails_closed(tmp_path: Path) -> None:
    snapshot, bundle = _bundle()
    manifest = tmp_path / "active_model_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "model_id": "accepted-but-missing",
                "adapter_kind": "temporal_checkpoint",
                "acceptance_status": "accepted",
                "promotion_status": "approved",
                "model_role": "primary_pf",
                "artifact_uri": str(tmp_path / "missing.pt"),
                "artifact_hash": "sha256:" + "0" * 64,
                "feature_schema_hash": bundle.feature_schema_hash,
            }
        ),
        encoding="utf-8",
    )

    registry = ModelRegistry(tmp_path)
    active = registry.active_model_response()
    assert active.model_status == "checkpoint_failed"
    assert "artifact_not_found" in active.limitations
    with pytest.raises(RuntimeError, match="checkpoint_not_runnable"):
        registry.adapter().predict(demo_proposal(), snapshot, bundle)


def test_accepted_checkpoint_hash_mismatch_fails_closed(tmp_path: Path) -> None:
    artifact = tmp_path / "checkpoint.pt"
    artifact.write_bytes(b"checkpoint-bytes")
    manifest = tmp_path / "active_model_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "model_id": "accepted-bad-hash",
                "adapter_kind": "temporal_checkpoint",
                "acceptance_status": "accepted",
                "promotion_status": "approved",
                "model_role": "primary_pf",
                "artifact_uri": str(artifact),
                "artifact_hash": "sha256:" + "0" * 64,
            }
        ),
        encoding="utf-8",
    )

    active = ModelRegistry(tmp_path).active_model_response()

    assert active.model_status == "checkpoint_failed"
    assert "artifact_hash_mismatch" in active.limitations


def test_pf_checkpoint_at_0301_is_provisional_but_not_finally_approved(tmp_path: Path) -> None:
    manifest = tmp_path / "active_model_manifest.json"
    manifest.write_text(json.dumps(_checkpoint_manifest(tmp_path)), encoding="utf-8")

    active = ModelRegistry(tmp_path).active_model_response()
    provisional = validate_model_promotion(_checkpoint_manifest(tmp_path))
    final = validate_model_promotion(_checkpoint_manifest(tmp_path), PromotionPolicy(max_false_safe_rate=0.05))

    assert active.model_status == "checkpoint_provisional"
    assert active.promotion_status == "provisional"
    assert provisional.approved is True
    assert provisional.promotion_status == "provisional"
    assert final.approved is False
    assert "false_safe_rate_exceeds_threshold" in final.reasons


def test_best_start_checkpoint_remains_provisional_at_final_threshold(tmp_path: Path) -> None:
    manifest_payload = _checkpoint_manifest(tmp_path, false_safe_rate=0.04)
    (tmp_path / "active_model_manifest.json").write_text(json.dumps(manifest_payload), encoding="utf-8")

    active = ModelRegistry(tmp_path).active_model_response()

    assert active.model_status == "checkpoint_provisional"
    assert active.promotion_status == "provisional"
    assert active.model_tier == "best_start"


def test_ultimate_checkpoint_at_final_threshold_is_approved(tmp_path: Path) -> None:
    manifest_payload = _checkpoint_manifest(tmp_path, false_safe_rate=0.04, model_tier="ultimate")
    (tmp_path / "active_model_manifest.json").write_text(json.dumps(manifest_payload), encoding="utf-8")

    active = ModelRegistry(tmp_path).active_model_response()

    assert active.model_status == "checkpoint_approved"
    assert active.promotion_status == "approved"
    assert active.model_tier == "ultimate"


def test_ultimate_checkpoint_requires_promotion_report(tmp_path: Path) -> None:
    manifest_payload = _checkpoint_manifest(tmp_path, false_safe_rate=0.04, model_tier="ultimate")
    (tmp_path / manifest_payload["promotion_report_uri"]).unlink()
    (tmp_path / "active_model_manifest.json").write_text(json.dumps(manifest_payload), encoding="utf-8")

    active = ModelRegistry(tmp_path).active_model_response()

    assert active.model_status == "checkpoint_failed"
    assert "promotion_report_not_found" in active.limitations


def test_proof_model_is_evidence_only_and_not_promotable(tmp_path: Path) -> None:
    (tmp_path / "active_model_manifest.json").write_text(
        json.dumps(
            {
                "model_id": "circuit_gnn_h96_l4",
                "adapter_kind": "evidence_only",
                "model_role": "primary_pf",
                "model_tier": "proof",
                "promotion_status": "candidate",
                "acceptance_status": "unaccepted",
                "metrics": {"false_safe_rate": 0.0},
            }
        ),
        encoding="utf-8",
    )

    registry = ModelRegistry(tmp_path)
    active = registry.active_model_response()

    assert active.model_status == "candidate"
    assert active.model_tier == "proof"
    assert "proof_model_not_promotable" in active.limitations
    snapshot, bundle = _bundle()
    with pytest.raises(RuntimeError, match="evidence_only_model_not_runnable"):
        registry.adapter().predict(demo_proposal(), snapshot, bundle)


def test_checkpoint_above_provisional_threshold_is_candidate(tmp_path: Path) -> None:
    manifest_payload = _checkpoint_manifest(tmp_path, false_safe_rate=0.36)
    (tmp_path / "active_model_manifest.json").write_text(json.dumps(manifest_payload), encoding="utf-8")

    active = ModelRegistry(tmp_path).active_model_response()

    assert active.model_status == "candidate"
    assert active.promotion_status == "candidate"
    assert "false_safe_rate_exceeds_threshold" in active.limitations


def test_wrong_model_role_cannot_be_active_primary(tmp_path: Path) -> None:
    manifest_payload = _checkpoint_manifest(tmp_path, model_role="repair_candidate")
    (tmp_path / "active_model_manifest.json").write_text(json.dumps(manifest_payload), encoding="utf-8")

    active = ModelRegistry(tmp_path).active_model_response()

    assert active.model_status == "candidate"
    assert "primary_pf_model_role_required" in active.limitations


def test_missing_calibration_or_ood_artifact_fails_closed(tmp_path: Path) -> None:
    manifest_payload = _checkpoint_manifest(tmp_path)
    (tmp_path / "calibration.json").unlink()
    (tmp_path / "active_model_manifest.json").write_text(json.dumps(manifest_payload), encoding="utf-8")

    missing_calibration = ModelRegistry(tmp_path).active_model_response()

    manifest_payload = _checkpoint_manifest(tmp_path)
    (tmp_path / "ood_support.json").unlink()
    (tmp_path / "active_model_manifest.json").write_text(json.dumps(manifest_payload), encoding="utf-8")
    missing_ood = ModelRegistry(tmp_path).active_model_response()

    assert missing_calibration.model_status == "checkpoint_failed"
    assert "calibration_not_found" in missing_calibration.limitations
    assert missing_ood.model_status == "checkpoint_failed"
    assert "ood_support_not_found" in missing_ood.limitations


def test_mock_manifest_remains_mock(tmp_path: Path) -> None:
    (tmp_path / "active_model_manifest.json").write_text(
        json.dumps({"model_id": "mock", "adapter_kind": "mock", "model_role": "primary_pf", "promotion_status": "mock"}),
        encoding="utf-8",
    )

    active = ModelRegistry(tmp_path).active_model_response()

    assert active.model_status == "mock"
    assert active.promotion_status == "mock"


@pytest.mark.artifact_integration
def test_packaged_plan3_registry_selects_pf_primary_and_keeps_opf_as_repair_candidate() -> None:
    registry_root = Path(__file__).parents[1] / "outputs" / "advisory" / "model_registry"
    registry = ModelRegistry(registry_root)

    active = registry.active_model_response()
    repair = registry.manifest_response("edge_temporal_opfnet_20260618_repair_candidate")

    assert active.model_id == "edge_temporal_pfnet_20260604_provisional"
    assert active.model_status == "checkpoint_provisional"
    assert active.model_role == "primary_pf"
    assert repair is not None
    assert repair.model_role == "repair_candidate"
    assert repair.model_status == "candidate"
