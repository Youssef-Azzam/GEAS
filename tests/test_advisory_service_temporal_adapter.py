from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from implementation_root.advisory_service.demo_fixtures import DEMO_AREA_ID, DEMO_SNAPSHOT_ID, demo_proposal
from implementation_root.advisory_service.feature_builder import FeatureBuilder
from implementation_root.advisory_service.model_registry import ModelRegistry
from implementation_root.advisory_service.schema_registry import SchemaRegistry
from implementation_root.advisory_service.snapshot_store import SnapshotStore


REPO_ROOT = Path(__file__).parents[1]
CHECKPOINT = (
    REPO_ROOT
    / "outputs"
    / "advisory"
    / "model_registry"
    / "edge_temporal_pfnet_20260604_provisional"
    / "edge_temporal_pfnet_best.pt"
)


def _sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _registry(tmp_path: Path) -> ModelRegistry:
    calibration = tmp_path / "calibration.json"
    ood = tmp_path / "ood_support.json"
    calibration.write_text(
        json.dumps(
            {
                "method": "split_conformal",
                "uq_method": "split_conformal",
                "ood_method": "area_held_out_support",
                "voltage_q": 0.015,
                "loading_q": 12.0,
            }
        ),
        encoding="utf-8",
    )
    ood.write_text(json.dumps({"method": "area_held_out_support", "area_count": 3772}), encoding="utf-8")
    manifest = {
        "model_id": "edge_temporal_pfnet_20260604_provisional",
        "adapter_kind": "temporal_checkpoint",
        "acceptance_status": "unaccepted",
        "model_role": "primary_pf",
        "promotion_status": "candidate",
        "feature_schema_hash": SchemaRegistry.active_schema().schema_hash,
        "data_manifest_id": "v3_empirical_balanced_plus_older_v3",
        "artifact_uri": str(CHECKPOINT),
        "artifact_hash": _sha256(CHECKPOINT),
        "calibration_uri": calibration.name,
        "calibration_hash": _sha256(calibration),
        "ood_support_uri": ood.name,
        "ood_support_hash": _sha256(ood),
        "false_safe_threshold": 0.35,
        "calibration": json.loads(calibration.read_text(encoding="utf-8")),
        "metrics": {"false_safe_rate": 0.30116345603662026},
        "split_integrity": {"strategy": "area_held_out", "passed": True, "leakage_detected": False},
        "model_tier": "best_start",
        "source_kind": "surrogate",
        "limitations": ["Provisional only; this checkpoint must not independently return OK."],
    }
    (tmp_path / "active_model_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return ModelRegistry(tmp_path)


def test_real_temporal_checkpoint_produces_deterministic_training_compatible_predictions(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    registry = _registry(tmp_path)
    snapshot = SnapshotStore.demo().load(DEMO_SNAPSHOT_ID, DEMO_AREA_ID)
    proposal = demo_proposal("safe")
    bundle = FeatureBuilder().build(snapshot, proposal)
    adapter = registry.adapter()

    first = adapter.predict(proposal, snapshot, bundle)
    second = adapter.predict(proposal, snapshot, bundle)

    assert first.model_status == "checkpoint_provisional"
    assert first.predictions == second.predictions
    assert first.predictions.v_max_pu == [None] * 48
    assert len(first.predictions.v_min_pu) == 48
    assert all(
        math.isfinite(value)
        for series in (
            first.predictions.v_min_pu,
            first.predictions.worst_edge_loading_percent,
            first.predictions.worst_trafo_loading_percent,
            first.predictions.stress_score,
        )
        for value in series
    )
    assert first.diagnostics["checkpoint_loaded"] is True
    assert first.diagnostics["tensor_shapes"] == {
        "x": [1, 48, len(snapshot.nodes), 31],
        "edge_index": [2, len(snapshot.edges) * 2],
        "edge_attr": [len(snapshot.edges) * 2, 26],
        "injection_summary": [1, 48, 6],
    }
    assert first.diagnostics["node_feature_columns"] == bundle.node_feature_columns
    assert first.diagnostics["edge_feature_columns"] == bundle.edge_feature_columns
