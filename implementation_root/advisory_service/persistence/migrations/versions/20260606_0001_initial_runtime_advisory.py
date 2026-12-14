"""initial runtime advisory schema

Revision ID: 20260606_0001
Revises:
Create Date: 2026-06-06
"""

from __future__ import annotations

from alembic import op

from implementation_root.advisory_service.persistence.models import Base


revision = "20260606_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    Base.metadata.create_all(op.get_bind())


def downgrade() -> None:
    Base.metadata.drop_all(op.get_bind())
