"""Record whether a reviewer could have seen the model's answer.

A ``human`` item is decided from scratch, and a person who has seen the model's answer
tends to agree with it. ``answer_withheld`` marks items queued while the API withholds
that answer; ``revealed_to`` and ``revealed_at`` record who asked to see it; and
``answer_exposure``, set on resolution, says which of ``withheld``, ``revealed`` or
``sent`` applied to the label.

``answer_withheld`` defaults to false, so items already queued keep the old behaviour.
The other columns are nullable without a default: items resolved before this migration
read as "not recorded". Adding them does not rewrite the table.

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-26
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None

JSONType = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    with op.batch_alter_table("review_items") as batch:
        batch.add_column(
            sa.Column("answer_withheld", sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch.add_column(sa.Column("revealed_to", JSONType, nullable=True))
        batch.add_column(sa.Column("revealed_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("answer_exposure", sa.String(16), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("review_items") as batch:
        batch.drop_column("answer_exposure")
        batch.drop_column("revealed_at")
        batch.drop_column("revealed_to")
        batch.drop_column("answer_withheld")
