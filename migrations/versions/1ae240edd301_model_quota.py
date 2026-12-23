"""Persistent chat request counters."""

import sqlalchemy as sa
from alembic import op

revision = "1ae240edd301"
down_revision = "2693362e7bcf"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "model_quota",
        sa.Column("scope", sa.String(), primary_key=True),
        sa.Column("window", sa.Integer(), nullable=False),
        sa.Column("used", sa.Integer(), nullable=False),
    )


def downgrade():
    op.drop_table("model_quota")
