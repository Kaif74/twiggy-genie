"""Fence chat generations and record durable request/action identities.

Keep the identifiable last request from a legacy conversation as an expired
tombstone. Its original payload is unavailable, so it must not be executed again.
Older history was never retained by the old application and cannot be recovered.
"""

import hashlib
import json
import time

import sqlalchemy as sa
from alembic import op

revision = "d46b81e4a513"
down_revision = "cd331e751a02"
branch_labels = None
depends_on = None


def hashed(value):
    return hashlib.sha256(value.encode()).hexdigest()


def upgrade():
    op.add_column(
        "conversations",
        sa.Column("generation", sa.Integer(), nullable=False, server_default="1"),
    )
    op.add_column("conversations", sa.Column("active_request", sa.String()))
    op.create_table(
        "chat_requests",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("owner", sa.String(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("cart", sa.String(), sa.ForeignKey("carts.id"), nullable=False),
        sa.Column("payload_hash", sa.String(), nullable=False),
        sa.Column("generation", sa.Integer(), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("lease", sa.String(), unique=True),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("created", sa.Float(), nullable=False),
        sa.Column("reply_expires", sa.Float()),
        sa.Column("reply", sa.JSON(none_as_null=True)),
        sa.Column("cart_revision", sa.Integer()),
    )
    op.create_index("ix_chat_requests_owner", "chat_requests", ["owner"])
    op.create_index("ix_chat_requests_cart", "chat_requests", ["cart"])
    op.create_table(
        "chat_action_receipts",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column(
            "request", sa.String(), sa.ForeignKey("chat_requests.id"), nullable=False
        ),
        sa.Column("operation", sa.String(), nullable=False),
        sa.Column("payload_hash", sa.String(), nullable=False),
        sa.Column("outcome", sa.String(), nullable=False),
        sa.Column("created", sa.Float(), nullable=False),
    )
    op.create_index("ix_chat_action_receipts_request", "chat_action_receipts", ["request"])

    conn = op.get_bind()
    legacy = sa.table(
        "conversations", sa.column("id"), sa.column("owner"), sa.column("last_id"),
        sa.column("state", sa.JSON()), sa.column("busy"), sa.column("reply", sa.JSON()),
        sa.column("revision"),
    )
    carts = sa.table("carts", sa.column("id"), sa.column("owner"))
    members = sa.table("members", sa.column("cart"), sa.column("user"))
    requests = sa.table(
        "chat_requests", sa.column("id"), sa.column("owner"), sa.column("cart"),
        sa.column("payload_hash"), sa.column("generation"), sa.column("revision"),
        sa.column("status"), sa.column("created"),
    )
    tombstones = {}
    for row in conn.execute(
        sa.select(legacy.c.id, legacy.c.owner, legacy.c.last_id).where(
            legacy.c.last_id.is_not(None)
        )
    ):
        if not row.last_id:
            continue
        allowed = conn.scalars(
            sa.select(carts.c.id).where(
                (carts.c.owner == row.owner)
                | carts.c.id.in_(
                    sa.select(members.c.cart).where(members.c.user == row.owner)
                )
            )
        ).all()
        for cid in allowed:
            aliases = (None, cid, "") if cid == row.owner else (cid,)
            if any(hashed(row.owner + "|" + str(alias)) == row.id for alias in aliases):
                name = hashed(json.dumps([row.owner, cid, row.last_id], separators=(",", ":")))
                tombstones[name] = {
                    "id": name, "owner": row.owner, "cart": cid,
                    "payload_hash": "legacy-unavailable", "generation": 0,
                    "revision": 0, "status": "expired", "created": time.time(),
                }
                break
    if tombstones:
        conn.execute(requests.insert(), list(tombstones.values()))

    # Old transient state has no defensible generation or receipt. Never carry
    # pending conversational approval or a busy marker into the new protocol.
    conn.execute(legacy.update().values(
        state={}, busy=0, last_id=None, reply={}, revision=sa.func.coalesce(legacy.c.revision, 0),
    ))


def downgrade():
    op.drop_index("ix_chat_action_receipts_request", table_name="chat_action_receipts")
    op.drop_table("chat_action_receipts")
    op.drop_index("ix_chat_requests_cart", table_name="chat_requests")
    op.drop_index("ix_chat_requests_owner", table_name="chat_requests")
    op.drop_table("chat_requests")
    op.drop_column("conversations", "active_request")
    op.drop_column("conversations", "generation")
