"""Store each decision's declared segment.

Nullable and without a default, so adding it does not rewrite the table. Decisions made
before a question declared segments stay null until ``dgate segments backfill``.

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-18
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("decisions", sa.Column("segment", sa.String(64), nullable=True))


def downgrade() -> None:
    op.drop_column("decisions", "segment")
