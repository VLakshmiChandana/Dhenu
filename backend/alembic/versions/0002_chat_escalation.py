"""Flag advisor answers that had to be escalated to an agri officer.

The advisor returns a cited answer when the retrieval layer covers the
question and escalates instead of guessing when it does not.  The flag was
computed but never stored, so an officer had no way of seeing which
questions were waiting for them.  It is persisted on the assistant message
and exposed through `GET /api/v1/admin/escalations`.

Revision ID: 0002_chat_escalation
Revises: 0001_initial
Create Date: 2026-10-26
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002_chat_escalation"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _column() -> sa.Column:
    return sa.Column(
        "needs_officer",
        sa.Boolean(),
        nullable=False,
        server_default=sa.false(),
    )


def upgrade() -> None:
    op.add_column("chat_messages", _column())
    op.create_index(
        "ix_chat_messages_needs_officer",
        "chat_messages",
        ["needs_officer"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_chat_messages_needs_officer", table_name="chat_messages")
    op.drop_column("chat_messages", "needs_officer")
