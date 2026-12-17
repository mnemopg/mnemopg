"""Add optional active retrieval settings to collections."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0004_collection_profile"
down_revision = "efe7e9afa5a7"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Keep existing collections on application defaults."""
    op.add_column(
        "collections",
        sa.Column("active_retrieval_profile", postgresql.JSONB(), nullable=True),
    )


def downgrade() -> None:
    """Remove active collection settings."""
    op.drop_column("collections", "active_retrieval_profile")
