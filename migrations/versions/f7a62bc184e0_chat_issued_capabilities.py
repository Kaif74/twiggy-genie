"""Remember chat-issued capability digests in their atomic action receipts.

The new columns are nullable for existing request/receipt rows; a legacy
request's exact view ownership and an old incomplete request's issued digest
cannot be reconstructed from its request hash. Old IDs stay bound as stale
replay tombstones, with no fabricated ownership. Existing quotes/challenges retain their normal short TTL
and any known typed pending capability can still be revoked. Drain old workers
before deploying the new receipt protocol. Do not rewrite d46b81's schema.
"""

import sqlalchemy as sa
from alembic import op

revision = "f7a62bc184e0"
down_revision = "d46b81e4a513"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("chat_requests", sa.Column("chat_scope", sa.String(), nullable=True))
    op.add_column("chat_action_receipts", sa.Column("capability_kind", sa.String(), nullable=True))
    op.add_column("chat_action_receipts", sa.Column("capability_hash", sa.String(), nullable=True))
    op.create_index("ix_chat_action_receipts_capability_hash", "chat_action_receipts", ["capability_hash"])


def downgrade():
    op.drop_index("ix_chat_action_receipts_capability_hash", table_name="chat_action_receipts")
    op.drop_column("chat_action_receipts", "capability_hash")
    op.drop_column("chat_action_receipts", "capability_kind")
    op.drop_column("chat_requests", "chat_scope")
