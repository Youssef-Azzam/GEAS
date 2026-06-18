"""Plan 3 promotion and indexed evaluation persistence.

Revision ID: 20260618_0002
Revises: 20260606_0001
Create Date: 2026-06-18
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "20260618_0002"
down_revision = "20260606_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    _add_evaluation_columns(inspector)
    inspector = sa.inspect(bind)
    _add_model_manifest_columns(inspector)
    _backfill_evaluations()
    _create_evaluation_indexes(sa.inspect(bind))
    _make_prediction_columns_nullable(sa.inspect(bind))


def downgrade() -> None:
    # Evaluation history is intentionally append-only. A destructive downgrade
    # would discard provenance, so Plan 3 does not remove persisted columns.
    pass


def _add_evaluation_columns(inspector) -> None:
    existing = {column["name"] for column in inspector.get_columns("evaluations")}
    columns = {
        "station_id": sa.Column("station_id", sa.String(length=256), nullable=True),
        "scenario_id": sa.Column("scenario_id", sa.String(length=512), nullable=True),
        "snapshot_id": sa.Column("snapshot_id", sa.String(length=256), nullable=True),
        "model_source": sa.Column("model_source", sa.String(length=256), nullable=True),
        "decision_source": sa.Column("decision_source", sa.String(length=64), nullable=True),
        "promotion_status": sa.Column("promotion_status", sa.String(length=64), nullable=True),
        "fixture_status": sa.Column("fixture_status", sa.String(length=32), nullable=True),
        "request_json_redacted": sa.Column("request_json_redacted", sa.JSON(), nullable=True),
    }
    for name, column in columns.items():
        if name not in existing:
            op.add_column("evaluations", column)


def _add_model_manifest_columns(inspector) -> None:
    existing = {column["name"] for column in inspector.get_columns("model_manifests")}
    columns = {
        "model_role": sa.Column("model_role", sa.String(length=64), nullable=True),
        "promotion_status": sa.Column("promotion_status", sa.String(length=64), nullable=True),
        "artifact_hash": sa.Column("artifact_hash", sa.String(length=128), nullable=True),
        "calibration_hash": sa.Column("calibration_hash", sa.String(length=128), nullable=True),
        "ood_support_hash": sa.Column("ood_support_hash", sa.String(length=128), nullable=True),
        "false_safe_threshold": sa.Column("false_safe_threshold", sa.Float(), nullable=True),
        "split_integrity_json": sa.Column("split_integrity_json", sa.JSON(), nullable=True),
    }
    for name, column in columns.items():
        if name not in existing:
            op.add_column("model_manifests", column)


def _backfill_evaluations() -> None:
    bind = op.get_bind()
    columns = {column["name"] for column in sa.inspect(bind).get_columns("evaluations")}
    if "snapshot_id" in columns:
        bind.execute(
            sa.text(
                "UPDATE evaluations SET snapshot_id = "
                "(SELECT proposals.snapshot_id FROM proposals WHERE proposals.proposal_id = evaluations.proposal_id) "
                "WHERE snapshot_id IS NULL"
            )
        )
    defaults = {
        "model_source": "unknown",
        "decision_source": "policy",
        "promotion_status": "candidate",
        "fixture_status": "live",
    }
    for column, value in defaults.items():
        if column in columns:
            bind.execute(sa.text(f"UPDATE evaluations SET {column} = :value WHERE {column} IS NULL"), {"value": value})


def _create_evaluation_indexes(inspector) -> None:
    existing = {index["name"] for index in inspector.get_indexes("evaluations")}
    desired = {
        "ix_evaluations_station_id": ["station_id"],
        "ix_evaluations_scenario_id": ["scenario_id"],
        "ix_evaluations_snapshot_id": ["snapshot_id"],
        "ix_evaluations_promotion_status": ["promotion_status"],
        "ix_evaluations_station_scenario_created": ["station_id", "scenario_id", "created_at"],
    }
    for name, columns in desired.items():
        if name not in existing:
            op.create_index(name, "evaluations", columns, unique=False)


def _make_prediction_columns_nullable(inspector) -> None:
    columns = {column["name"]: column for column in inspector.get_columns("prediction_steps")}
    targets = (
        "v_min_pu",
        "v_max_pu",
        "worst_edge_loading_percent",
        "worst_trafo_loading_percent",
        "stress_score",
    )
    with op.batch_alter_table("prediction_steps") as batch:
        for name in targets:
            if name in columns and columns[name].get("nullable") is False:
                batch.alter_column(name, existing_type=sa.Float(), nullable=True)
