"""Keep guest declarations scoped to their group membership."""

import sqlalchemy as sa
from alembic import op

revision = "cd331e751a02"
down_revision = "1ae240edd301"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("members", sa.Column("restrictions", sa.JSON(), nullable=True))


def downgrade():
    op.drop_column("members", "restrictions")
