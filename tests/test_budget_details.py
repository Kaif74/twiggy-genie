"""Live budget-display metadata must not change checkout authority."""

import json
from uuid import uuid4

import pytest

from genie import app as a
from genie import db as d
from tests.conftest import bearer
from tests.test_api_mcp import mcp_call, mcp_session, web_user


async def say(client, raw, text, cart_id=None):
    res = await client.post(
        "/api/chat",
        headers=bearer(raw),
        json={"text": text, "request_id": uuid4().hex, "cart_id": cart_id},
    )
    assert res.status_code == 200
    rows = [json.loads(line) for line in res.text.splitlines()]
    return next(row["done"] for row in rows if "done" in row)


async def cart(client, raw, cart_id=None):
    res = await client.get(
        "/api/cart", headers=bearer(raw), params={"cart_id": cart_id} if cart_id else {}
    )
    assert res.status_code == 200
    return res.json()


@pytest.mark.asyncio
async def test_live_order_cap_separate_from_saved_budget_and_quote_snapshot(client):
    raw, _ = web_user(budget=420)
    async with a.app.router.lifespan_context(a.app):
        blank = await cart(client, raw)
        assert blank["order_limit"] is None and blank["budget"] == 420
        assert blank["owner_saved_budget"] == 420

        add = await client.post(
            "/api/cart/items",
            headers=bearer(raw),
            json={"dish_id": "D0160", "constraints": {"max_total": 250}},
        )
        assert add.status_code == 200 and add.json()["order_limit"] == 250
        orig = await cart(client, raw)
        assert orig["budget"] == orig["order_limit"] == 250

        quote = await client.post("/api/orders/preview", headers=bearer(raw), json={})
        assert quote.status_code == 200 and quote.json()["order_limit"] == 250
        token = quote.json()["confirmation_id"]
        with d.transaction(False) as db:
            stored = db.get(d.Preview, d.digest(token))
            assert stored.stage == "first"
            # Additive live-view fields are intentionally not quote authority.
            assert "order_limit" not in stored.snapshot["cart"]

        me = (await client.get("/api/me", headers=bearer(raw))).json()
        saved = await client.patch(
            "/api/me",
            headers=bearer(raw),
            json={"profile": {**me["profile"], "budget": 600}},
        )
        assert saved.status_code == 200
        updated = await cart(client, raw)
        assert updated["order_limit"] == updated["budget"] == 250
        assert updated["owner_saved_budget"] == 600
        assert updated["items"] == orig["items"]
        assert saved.json()["profile"]["budget"] == 600
        with d.transaction(False) as db:
            assert db.get(d.Preview, d.digest(token)).stage == "stale"

        async with mcp_session(raw) as session:
            viewed = await mcp_call(session, "view_cart")
            assert viewed["order_limit"] == viewed["budget"] == 250
            assert viewed["revision"] == updated["revision"]

        # A deliberate existing command can change the hard cap; saved profile
        # budget remains distinct and the effective limit is the lower value.
        reply = await say(client, raw, "set limit 700")
        assert reply["kind"] == "cart"
        changed = await cart(client, raw)
        assert changed["order_limit"] == 700 and changed["budget"] == 600
        assert changed["items"] == orig["items"]
        assert changed["revision"] == updated["revision"] + 1
        assert (await client.get("/api/me", headers=bearer(raw))).json()[
            "profile"
        ]["budget"] == 600
        with d.transaction(False) as db:
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_group_budget_metadata_read_only_for_members_and_stale_cap_unchanged(client):
    host, _ = web_user(budget=420)
    guest, _ = web_user(budget=100)
    outsider, _ = web_user()
    group = (
        await client.post("/api/groups", headers=bearer(host), json={})
    ).json()
    cid = group["cart_id"]
    joined = await client.post(
        "/api/groups/join", headers=bearer(guest), json={"invite": group["invite"]}
    )
    assert joined.status_code == 200
    async with a.app.router.lifespan_context(a.app):
        initial = await cart(client, host, cid)
        denied = await client.get(
            "/api/cart", headers=bearer(outsider), params={"cart_id": cid}
        )
        assert denied.status_code == 404
        group_limit = await say(client, host, "set group limit 159", cid)
        assert group_limit["kind"] == "cart"
        for actor in (host, guest):
            current = await cart(client, actor, cid)
            assert current["order_limit"] == current["budget"] == 159
            # Do not disclose another member's saved budget or allowance.
            assert "saved_budget" not in current
            if actor == host:
                assert current["owner_saved_budget"] == 420
            else:
                assert "owner_saved_budget" not in current
        guest_before = await cart(client, guest, cid)
        guest_denied = await say(client, guest, "set group limit 999", cid)
        assert guest_denied["kind"] == "blocked"
        assert await cart(client, guest, cid) == guest_before
        stale = await client.post(
            "/api/cart/items",
            headers=bearer(host),
            json={
                "cart_id": cid,
                "operation": "limit",
                "new_limit": 999,
                "expected_revision": initial["revision"],
            },
        )
        assert stale.status_code == 409 and stale.json()["code"] == "STALE"
        assert await cart(client, host, cid) == {
            **guest_before,
            "host": True,
            "owner_saved_budget": 420,
        }
        with d.transaction(False) as db:
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_zero_hard_cap_and_one_time_allowance_are_not_confused(client):
    raw, _ = web_user(budget=300)
    first = await client.post(
        "/api/cart/items", headers=bearer(raw), json={"dish_id": "D0001"}
    )
    assert not first.json()["ok"]
    challenge = first.json()["budget_challenge"]
    approved = await client.post(
        "/api/cart/items",
        headers=bearer(raw),
        json={"dish_id": "D0001", "budget_approval": challenge},
    )
    assert approved.json()["ok"] and approved.json()["budget"] == 343
    assert approved.json()["order_limit"] is None
    # Explicit zero is a real cap, not the absence of a cap.
    blocked = await client.post(
        "/api/cart/items",
        headers=bearer(raw),
        json={
            "operation": "limit",
            "new_limit": 0,
            "expected_revision": approved.json()["revision"],
        },
    )
    assert blocked.status_code == 200
    updated = blocked.json()
    assert updated["order_limit"] == updated["budget"] == 0
    assert "BUDGET" in updated["blockers"]
    refused = await client.post("/api/orders/preview", headers=bearer(raw), json={})
    assert refused.status_code == 409
    with d.transaction(False) as db:
        assert not list(db.scalars(d.select(d.Order)))
