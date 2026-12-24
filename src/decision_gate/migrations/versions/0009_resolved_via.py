"""Record how each resolution's reviewer was established.

``resolved_via`` is ``proxy`` when an authenticating proxy vouched for the person,
``client`` when the API client named them, and ``cli`` for ``dgate reviews resolve``.
Nullable and without a default, so adding it does not rewrite the table: items resolved
before it stay null, which reads as "not recorded", not as any of the three.

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-24
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("review_items", sa.Column("resolved_via", sa.String(16), nullable=True))


def downgrade() -> None:
    op.drop_column("review_items", "resolved_via")
