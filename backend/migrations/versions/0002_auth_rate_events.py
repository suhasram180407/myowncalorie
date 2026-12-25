"""Persist authentication throttle attempts across worker restarts."""
from alembic import op
import sqlalchemy as sa

revision = "0002_auth_rate_events"
down_revision = "0001_initial"
branch_labels = None
depends_on = None

def upgrade():
    op.create_table(
        "auth_rate_events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("key_hash", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_auth_rate_events_key_hash", "auth_rate_events", ["key_hash"])
    op.create_index("ix_auth_rate_events_created_at", "auth_rate_events", ["created_at"])

def downgrade():
    op.drop_index("ix_auth_rate_events_created_at", table_name="auth_rate_events")
    op.drop_index("ix_auth_rate_events_key_hash", table_name="auth_rate_events")
    op.drop_table("auth_rate_events")
