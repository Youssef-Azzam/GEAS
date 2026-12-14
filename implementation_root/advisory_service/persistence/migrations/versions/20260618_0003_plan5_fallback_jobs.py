"""Plan 5 fallback job persistence.

Revision ID: 20260618_0003
Revises: 20260618_0002
Create Date: 2026-06-18
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = "20260618_0003"
down_revision = "20260618_0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    existing = {column["name"] for column in inspector.get_columns("jobs")}
    columns = {
        "job_type": sa.Column("job_type", sa.String(length=64), nullable=True),
        "proposal_hash": sa.Column("proposal_hash", sa.String(length=128), nullable=True),
        "station_id": sa.Column("station_id", sa.String(length=256), nullable=True),
        "scenario_id": sa.Column("scenario_id", sa.String(length=512), nullable=True),
        "parent_audit_id": sa.Column("parent_audit_id", sa.String(length=256), nullable=True),
        "result_audit_id": sa.Column("result_audit_id", sa.String(length=256), nullable=True),
        "engine": sa.Column("engine", sa.String(length=128), nullable=True),
        "queue_backend": sa.Column("queue_backend", sa.String(length=64), nullable=True),
        "request_json_redacted": sa.Column("request_json_redacted", sa.JSON(), nullable=True),
        "result_json_redacted": sa.Column("result_json_redacted", sa.JSON(), nullable=True),
        "events_json": sa.Column("events_json", sa.JSON(), nullable=True),
        "reason_codes_json": sa.Column("reason_codes_json", sa.JSON(), nullable=True),
        "fallback_result_json": sa.Column("fallback_result_json", sa.JSON(), nullable=True),
        "duration_seconds": sa.Column("duration_seconds", sa.Float(), nullable=True),
    }
    for name, column in columns.items():
        if name not in existing:
            op.add_column("jobs", column)

    bind = op.get_bind()
    bind.execute(
        sa.text(
            "UPDATE jobs SET job_type = 'advisory_evaluation' "
            "WHERE job_type IS NULL"
        )
    )
    bind.execute(sa.text("UPDATE jobs SET request_json_redacted = '{}' WHERE request_json_redacted IS NULL"))
    bind.execute(sa.text("UPDATE jobs SET result_json_redacted = '{}' WHERE result_json_redacted IS NULL"))
    bind.execute(sa.text("UPDATE jobs SET events_json = '[]' WHERE events_json IS NULL"))
    bind.execute(sa.text("UPDATE jobs SET reason_codes_json = '[]' WHERE reason_codes_json IS NULL"))

    inspector = sa.inspect(bind)
    existing_indexes = {index["name"] for index in inspector.get_indexes("jobs")}
    desired = {
        "ix_jobs_job_type": ["job_type"],
        "ix_jobs_proposal_hash": ["proposal_hash"],
        "ix_jobs_station_id": ["station_id"],
        "ix_jobs_scenario_id": ["scenario_id"],
        "ix_jobs_parent_audit_id": ["parent_audit_id"],
        "ix_jobs_result_audit_id": ["result_audit_id"],
        "ix_jobs_type_proposal_hash": ["job_type", "proposal_hash"],
        "ix_jobs_station_scenario_created": ["station_id", "scenario_id", "created_at"],
    }
    for name, columns in desired.items():
        if name not in existing_indexes:
            op.create_index(name, "jobs", columns, unique=False)


def downgrade() -> None:
    # Fallback evidence is append-only; destructive downgrade is intentionally disabled.
    pass
