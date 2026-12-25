"""Initial relational schema. Generated from the reviewed declarative metadata."""
from alembic import op
from backend.app.db import Base
from backend.app import models  # noqa: F401

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None

def upgrade():
    # Freeze the original table set: later migration revisions own their additions.
    Base.metadata.create_all(bind=op.get_bind(), tables=[table for table in Base.metadata.sorted_tables if table.name != "auth_rate_events"])

def downgrade():
    Base.metadata.drop_all(bind=op.get_bind())
