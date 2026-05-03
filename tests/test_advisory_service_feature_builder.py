from __future__ import annotations

import pytest

from implementation_root.advisory_service.demo_fixtures import DEMO_AREA_ID, DEMO_SNAPSHOT_ID, demo_proposal
from implementation_root.advisory_service.feature_builder import FeatureBuilder, FeatureInputError, FeatureLeakageError
from implementation_root.advisory_service.snapshot_store import SnapshotStore


def test_fixture_schedule_builds_model_ready_tensors() -> None:
    snapshot = SnapshotStore.demo().load(DEMO_SNAPSHOT_ID, DEMO_AREA_ID)
    bundle = FeatureBuilder().build(snapshot, demo_proposal())

    assert bundle.horizon_steps == 48
    assert bundle.node_feature_width == 31
    assert bundle.edge_feature_width == 26
    assert len(bundle.node_features) == len(snapshot.nodes)
    assert len(bundle.temporal_node_features) == 48
    assert all(len(step) == len(snapshot.nodes) for step in bundle.temporal_node_features)
    assert all(len(row) == 31 for step in bundle.temporal_node_features for row in step)
    assert len(bundle.edge_features) == len(snapshot.edges) * 2
    assert all(len(row) == 26 for row in bundle.edge_features)
    assert len(bundle.edge_index) == 2
    assert len(bundle.edge_index[0]) == len(snapshot.edges) * 2
    assert len(bundle.injection_summary_features) == 48
    assert all(len(row) == 6 for row in bundle.injection_summary_features)
    assert len(bundle.temporal_node_injections_kw) == 48
    assert len(bundle.node_feature_columns) == 31
    assert len(bundle.edge_feature_columns) == 26
    assert bundle.feature_schema_hash


def test_schedule_changes_only_ev_injection_components() -> None:
    snapshot = SnapshotStore.demo().load(DEMO_SNAPSHOT_ID, DEMO_AREA_ID)
    base = demo_proposal()
    shifted_step = base.submitted_schedule[10].model_copy(update={"ev_kw": 21.0})
    changed = base.model_copy(
        update={"submitted_schedule": [*base.submitted_schedule[:10], shifted_step, *base.submitted_schedule[11:]]}
    )
    builder = FeatureBuilder()

    bundle_a = builder.build(snapshot, base)
    bundle_b = builder.build(snapshot, changed)

    assert bundle_a.node_features != bundle_b.node_features
    assert bundle_a.temporal_node_features != bundle_b.temporal_node_features
    assert bundle_a.edge_features == bundle_b.edge_features
    assert bundle_a.temporal_node_injections_kw != bundle_b.temporal_node_injections_kw


def test_leakage_detector_fails_if_solved_labels_enter_runtime_inputs() -> None:
    snapshot = SnapshotStore.demo().load(DEMO_SNAPSHOT_ID, DEMO_AREA_ID)
    leaked = snapshot.model_copy(update={"nodes": [{**snapshot.nodes[0], "vm_pu": 0.98}, *snapshot.nodes[1:]]})

    with pytest.raises(FeatureLeakageError):
        FeatureBuilder().build(leaked, demo_proposal())


def test_unknown_proposal_node_fails_instead_of_reassigning_load() -> None:
    snapshot = SnapshotStore.demo().load(DEMO_SNAPSHOT_ID, DEMO_AREA_ID)
    proposal = demo_proposal()
    schedule = [step.model_copy(update={"node_id": "missing-node"}) for step in proposal.submitted_schedule]
    invalid = proposal.model_copy(update={"submitted_schedule": schedule})

    with pytest.raises(FeatureInputError, match="unknown_proposal_node_id"):
        FeatureBuilder().build(snapshot, invalid)
