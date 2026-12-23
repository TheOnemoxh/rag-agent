"""Indexes for foreign keys the API filters or joins on.

Revision ID: 0002
Revises: 0001
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Deleting a document cascades to its articles; retention deletes conversations.
    op.create_index("ix_articles_document_id", "articles", ["document_id"])
    op.create_index("ix_traces_conversation_id", "traces", ["conversation_id"])


def downgrade() -> None:
    op.drop_index("ix_traces_conversation_id", table_name="traces")
    op.drop_index("ix_articles_document_id", table_name="articles")
