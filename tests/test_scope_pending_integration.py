"""Cross-track visible-scope + typed capability + replay integration gates."""

import asyncio
import json
from uuid import uuid4

import pytest

from genie import agent as ag
from genie import app as a
from genie import chat_replay as replay
from genie import db as d
from tests.conftest import bearer
from tests.test_api_mcp import web_user
from tests.test_chat_replay import ledger
from tests.test_visible_chat_scope import choice, say, snapshot


def actor(budget=5000):
    raw, _ = web_user(city="Delhi", diet="veg", budget=budget)
    with d.transaction(False) as db:
        return raw, d.identify(db, raw)


def quote_stage(uid, view):
    question = snapshot(uid, view)["chat"]["pending"]
    assert question["kind"] == "checkout_first"
    key = d.digest(question["confirmation_id"])
    with d.transaction(False) as db:
        return key, db.get(d.Preview, key).stage


def stage(key):
    with d.transaction(False) as db:
        return db.get(d.Preview, key).stage


def challenge(uid):
    with d.transaction(False) as db:
        return db.get(d.Cart, uid).challenge


async def reset(client, raw, view, cid=None):
    response = await client.post("/api/chat/reset", headers=bearer(raw), json={"view_id": view, "cart_id": cid})
    assert response.status_code == 200, response.text


@pytest.mark.asyncio
async def test_reset_and_decline_revoke_only_this_visible_views_quote(client):
    raw, u = actor()
    v1, v2, v3 = uuid4().hex, uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        assert (await say(client, raw, "add D0505", v1))[1]["kind"] == "preview"
        first, first_stage = quote_stage(u.id, v1)
        assert first_stage == "first"
        # No pending question exists in the second view. A bare affirmative
        # must not borrow the first view's real quote.
        assert (await say(client, raw, "yes", v2))[1]["kind"] == "clarify"
        assert stage(first) == "first"
        rid2 = uuid4().hex
        second_reply = await say(client, raw, "review", v2, rid=rid2)
        second, second_stage = quote_stage(u.id, v2)
        assert second_reply[1]["kind"] == "preview" and second_stage == "first"
        assert stage(first) == "stale" and second != first
        await reset(client, raw, v1, u.id)
        assert stage(second) == "first"
        assert await say(client, raw, "review", v2, rid=rid2) == second_reply
        assert snapshot(u.id, v1)["chat"] == {}
        # A fresh direct preview (unrelated to any view) must also survive
        # decline/reset of an earlier chat quote.
        third = await client.post("/api/orders/preview", headers=bearer(raw), json={})
        direct = d.digest(third.json()["confirmation_id"])
        assert stage(second) == "stale" and stage(direct) == "first"
        decline_id = uuid4().hex
        assert (await say(client, raw, "no", v2, rid=decline_id))[1]["kind"] == "declined"
        assert stage(direct) == "first"
        assert any(r.operation == "revoke_chat_capability" for r in ledger(u.id, decline_id)[1])
        await reset(client, raw, v3)
        assert stage(direct) == "first" and snapshot(u.id)["items"] == [("D0505", 1)]
        # Now revoke the exact, still-current visible quote by reset.
        await say(client, raw, "review", v1)
        current, _ = quote_stage(u.id, v1)
        assert stage(current) == "first"
        await reset(client, raw, v1)
        assert stage(current) == "stale" and snapshot(u.id)["items"] == [("D0505", 1)]


@pytest.mark.asyncio
async def test_newer_view_budget_challenge_survives_old_decline_and_reset(client):
    raw, u = actor(budget=120)
    v1, v2 = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        assert (await say(client, raw, "add D0505", v1))[1]["kind"] == "preview"
        assert (await say(client, raw, "add D0505", v1))[1]["kind"] == "budget"
        old = challenge(u.id)
        rid = uuid4().hex
        new_reply = await say(client, raw, "add D0505", v2, rid=rid)
        assert new_reply[1]["kind"] == "budget"
        new = challenge(u.id)
        assert old["key"] != new["key"]
        # Old affirmative is a stale budget token and cannot replace or
        # consume the newest challenge. No valid confirmation is submitted.
        inactive = await say(client, raw, "yes", v1)
        assert inactive[1]["kind"] in {"clarify", "blocked"}
        assert challenge(u.id) == new
        await reset(client, raw, v1)
        assert challenge(u.id) == new
        assert await say(client, raw, "add D0505", v2, rid=rid) == new_reply
        decline = uuid4().hex
        assert (await say(client, raw, "no", v2, rid=decline))[1]["kind"] == "declined"
        assert not challenge(u.id)
        assert any(r.operation == "revoke_chat_capability" for r in ledger(u.id, decline)[1])
        assert snapshot(u.id)["items"] == [("D0505", 1)]


@pytest.mark.asyncio
async def test_expired_worker_revoke_cannot_touch_newer_other_view_quote(client, monkeypatch):
    raw, u = actor()
    v1, v2, rid = uuid4().hex, uuid4().hex, uuid4().hex
    entered, release = asyncio.Event(), asyncio.Event()
    original = ag.Turn.run

    async def held(self):
        if self.request_id == rid:
            entered.set()
            await release.wait()
        return await original(self)

    async with a.app.router.lifespan_context(a.app):
        await say(client, raw, "add D0505", v1)
        old, _ = quote_stage(u.id, v1)
        with monkeypatch.context() as patch:
            patch.setattr(ag.Turn, "run", held)
            task = asyncio.create_task(client.post("/api/chat", headers=bearer(raw), json={
                "text": "no", "view_id": v1, "request_id": rid,
            }))
            try:
                await asyncio.wait_for(entered.wait(), 10)
                with d.transaction() as db:
                    db.get(d.Chat, replay.scope_key(u.id, u.id, v1)).busy = d.now() - 1
                await reset(client, raw, v1)
                assert stage(old) == "stale"
                await say(client, raw, "review", v2)
                fresh, _ = quote_stage(u.id, v2)
                assert stage(fresh) == "first"
            finally:
                release.set()
            response = await asyncio.wait_for(task, 15)
        events = [json.loads(line) for line in response.text.splitlines()]
        assert any(e.get("code") == "CHAT_STALE" for e in events) and not any("done" in e for e in events)
        assert stage(fresh) == "first" and ledger(u.id, rid)[1] == []
        assert snapshot(u.id)["items"] == [("D0505", 1)]


@pytest.mark.asyncio
async def test_cart_read_retires_scope_token_but_preserves_read_only_refinement(client):
    raw, _ = web_user(city="Bengaluru", diet="veg", allergens=["peanut"], budget=500)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    v1, v2 = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        _, old = await say(client, raw, "Show desserts under 250", v1)
        _, other = await say(client, raw, "Show dosa under 500", v2)
        await say(client, raw, "view cart", v1)
        assert "result_set" not in snapshot(uid, v1)["chat"]
        assert snapshot(uid, v2)["chat"]["result_set"]["id"] == other["result_set"]["id"]
        selected = choice(old)
        stale = await say(client, raw, "add " + selected["dish_id"], v1, select=selected)
        assert stale[0] == 409 and stale[1]["code"] == "STALE_SELECTION"
        assert (await say(client, raw, "add it", v1))[1]["kind"] == "clarify"
        assert snapshot(uid)["items"] == []
        # The user's fresh browse refinement is still read-only and its new
        # exact token can authorize a specific eligible selection.
        _, fresh = await say(client, raw, "Show desserts under 160", v1)
        selected = choice(fresh)
        assert (await say(client, raw, "add " + selected["dish_id"], v1, select=selected))[1]["kind"] == "preview"
        assert snapshot(uid)["items"] == [(selected["dish_id"], 1)]
        assert snapshot(uid)["rules"]["max_total"] == 159
