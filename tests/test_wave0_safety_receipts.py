"""Regression fixtures for declaration/correction receipt transactions, no orders."""
import asyncio
from uuid import uuid4

import pytest

from genie import agent as ag
from genie import app as a
from genie import chat_replay as replay
from genie import db as d
from tests.conftest import bearer
from tests.test_api_mcp import web_user
from tests.test_chat_replay import chat, expire, ledger, reset, state

DECLARATION = "I cannot eat dairy; मुझे कद्दू और तिल से एलर्जी है"
CLEAR = "clear unverified restriction: कद्दू"


def customer():
    raw, _ = web_user(city="Bengaluru", diet="veg", allergens=["peanut"])
    with d.transaction(False) as db:
        return raw, d.identify(db, raw).id


def quote_stages(uid):
    with d.transaction(False) as db:
        return [x.stage for x in db.scalars(d.select(d.Preview).where(d.Preview.cart == uid))]


def food_state(uid, names):
    saved = state(uid)
    assert saved["rules"]["allergens"] == ["dairy"]
    assert saved["rules"]["unverified_food_names"] == names
    assert saved["rules"]["unverified_food_restriction"]
    with d.transaction(False) as db:
        assert db.get(d.User, uid).profile["allergens"] == ["peanut"]
    return saved


@pytest.mark.asyncio
async def test_declaration_and_unicode_clear_postcommit_loss_each_receipt_once(client, monkeypatch):
    raw, uid = customer()
    first_id, clear_id = uuid4().hex, uuid4().hex
    original = ag.Turn.direct_write

    def fail_after(expected):
        def wrapped(self, operation, args, callback):
            result = original(self, operation, args, callback)
            if operation == expected:
                raise RuntimeError("synthetic loss after commit")
            return result
        return wrapped

    async with a.app.router.lifespan_context(a.app):
        # Known dairy-labelled item can be quoted before the explicit restriction;
        # never send checkout confirmation.
        assert (await client.post("/api/cart/items", headers=bearer(raw), json={"dish_id":"D0160"})).status_code == 200
        assert (await client.post("/api/orders/preview", headers=bearer(raw), json={})).status_code == 200
        old_rev = state(uid)["cart_revision"]
        assert quote_stages(uid) == ["first"]

        with monkeypatch.context() as patch:
            patch.setattr(ag.Turn, "direct_write", fail_after("declare_food_restrictions"))
            reply = await chat(client, raw, DECLARATION, first_id)
        assert reply[1]["code"] == "CHAT_RECOVERY_REQUIRED"
        after = food_state(uid, ["sesame", "कद्दू"])
        assert after["cart_revision"] == old_rev + 1 and after["lines"] == [("D0160", 1)]
        assert quote_stages(uid) == ["stale"]
        record, receipts = ledger(uid, first_id)
        assert record.status == "interrupted" and [x.operation for x in receipts] == ["declare_food_restrictions"]
        retry = await chat(client, raw, DECLARATION, first_id)
        assert retry[0] == 409 and retry[1]["code"] == "CHAT_RECOVERY_REQUIRED"
        assert state(uid) == after

        # Reset may discard interrupted conversation, but cannot remove
        # durable declared food constraints.
        await reset(client, raw)
        before_clear = food_state(uid, ["sesame", "कद्दू"])
        with monkeypatch.context() as patch:
            patch.setattr(ag.Turn, "direct_write", fail_after("clear_unverified_restriction"))
            cleared = await chat(client, raw, CLEAR, clear_id)
        assert cleared[1]["code"] == "CHAT_RECOVERY_REQUIRED"
        final = food_state(uid, ["sesame"])
        assert final["cart_revision"] == before_clear["cart_revision"] + 1
        assert final["lines"] == before_clear["lines"]
        record, receipts = ledger(uid, clear_id)
        assert record.status == "interrupted" and [x.operation for x in receipts] == ["clear_unverified_restriction"]
        for prompt, rid in ((CLEAR, clear_id), (DECLARATION, first_id)):
            stale = await chat(client, raw, prompt, rid)
            assert stale[0] == 409 and stale[1]["code"] in {"CHAT_RECOVERY_REQUIRED", "CHAT_STALE"}
            assert state(uid) == final
        assert quote_stages(uid) == ["stale"]
        fresh = await client.post("/api/orders/preview", headers=bearer(raw), json={})
        assert fresh.status_code == 409
        assert state(uid)["lines"] == [("D0160", 1)]


@pytest.mark.asyncio
async def test_clear_receipt_failure_rolls_back_and_old_request_does_not_clear(client, monkeypatch):
    raw, uid = customer()
    rid = uuid4().hex
    original = replay.after_action
    reached = False

    def fail_receipt(db, record, operation, marker, *args, **kwargs):
        nonlocal reached
        if operation == "clear_unverified_restriction":
            reached = True
            raise RuntimeError("synthetic pre-receipt commit failure")
        return original(db, record, operation, marker, *args, **kwargs)

    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, DECLARATION)
        before = food_state(uid, ["sesame", "कद्दू"])
        with monkeypatch.context() as patch:
            patch.setattr(replay, "after_action", fail_receipt)
            await chat(client, raw, CLEAR, rid)
        assert reached
        record, receipts = ledger(uid, rid)
        assert record.status == "interrupted" and not receipts
        after = food_state(uid, ["sesame", "कद्दू"])
        assert after["cart_revision"] == before["cart_revision"] and after["lines"] == before["lines"]
        retry = await chat(client, raw, CLEAR, rid)
        assert retry[0] == 409 and retry[1]["code"] == "CHAT_RECOVERY_REQUIRED"
        assert food_state(uid, ["sesame", "कद्दू"]) == after


@pytest.mark.asyncio
async def test_expired_old_worker_cannot_clear_named_food_hold_after_reset(client, monkeypatch):
    raw, uid = customer()
    rid = uuid4().hex
    entered, release = asyncio.Event(), asyncio.Event()
    original = ag.Turn.run

    async def delayed(self):
        if self.request_id == rid:
            entered.set()
            await release.wait()
        return await original(self)

    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, DECLARATION)
        before_reset = food_state(uid, ["sesame", "कद्दू"])
        with monkeypatch.context() as patch:
            patch.setattr(ag.Turn, "run", delayed)
            task = asyncio.create_task(chat(client, raw, CLEAR, rid))
            try:
                await asyncio.wait_for(entered.wait(), 10)
                expire(uid)
                await reset(client, raw)
                await chat(client, raw, "view cart")
                before = food_state(uid, ["sesame", "कद्दू"])
            finally:
                release.set()
            response = await asyncio.wait_for(task, 10)
        assert response[1]["code"] == "CHAT_STALE"
        final = food_state(uid, ["sesame", "कद्दू"])
        assert final == before and final["cart_revision"] == before_reset["cart_revision"]
        assert not ledger(uid, rid)[1]
