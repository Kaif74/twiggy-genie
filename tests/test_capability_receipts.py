"""Local simulated chat cleanup after interrupted review/offer responses."""

import asyncio
import json
from uuid import uuid4

import pytest

from genie import agent as ag
from genie import app as a
from genie import chat_replay as replay
from genie import db as d
from tests.conftest import bearer
from tests.test_chat_replay import internal_mcp, invoke, ledger
from tests.test_scope_pending_integration import actor, challenge, reset, stage
from tests.test_visible_chat_scope import say, snapshot


def issued_receipt(uid, rid, kind, token):
    record, receipts = ledger(uid, rid)
    matches = [r for r in receipts if r.capability_kind == kind]
    assert len(matches) == 1
    receipt = matches[0]
    assert receipt.capability_hash == d.digest(token)
    assert token not in str(record.reply)
    return record


def is_current(uid, kind, token):
    return stage(d.digest(token)) in {"first", "second"} if kind == "checkout" else challenge(uid).get("key") == d.digest(token)


async def seed(client, raw):
    r = await client.post("/api/cart/items", headers=bearer(raw), json={"dish_id": "D0505"})
    assert r.status_code == 200 and r.json()["total"] == 92


async def interrupted_response(client, raw, rid, view, text):
    response = await client.post("/api/chat", headers=bearer(raw), json={"text": text, "request_id": rid, "view_id": view})
    assert response.status_code == 200
    events = [json.loads(l) for l in response.text.splitlines() if l]
    assert any(e.get("code") == "CHAT_RECOVERY_REQUIRED" for e in events)
    assert not any("done" in e for e in events)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,tool,key", [("checkout", "preview_order", "confirmation_id"), ("budget", "add_to_cart", "budget_challenge")])
async def test_postcommit_interrupted_review_or_offer_removed_before_new_chat(client, monkeypatch, kind, tool, key):
    raw, u = actor(budget=119 if kind == "budget" else 5000)
    rid, view = uuid4().hex, uuid4().hex
    observed = []
    original = ag.Turn.tool

    async def lose(self, method, **kwargs):
        response = await original(self, method, **kwargs)
        if self.request_id == rid and method == tool and response.get(key):
            observed.append(response[key])
            raise RuntimeError("synthetic lost commerce response")
        return response

    async with a.app.router.lifespan_context(a.app):
        if kind == "budget":
            await seed(client, raw)
        with monkeypatch.context() as patch:
            patch.setattr(ag.Turn, "tool", lose)
            await interrupted_response(client, raw, rid, view, "add D0505")
        assert len(observed) == 1
        token = observed[0]
        record = issued_receipt(u.id, rid, kind, token)
        assert record.chat_scope == replay.scope_key(u.id, u.id, view)
        assert record.status == "interrupted"
        assert not is_current(u.id, kind, token)
        replayed = await say(client, raw, "add D0505", view, rid=rid)
        assert replayed[0] == 409 and replayed[1]["code"] == "CHAT_RECOVERY_REQUIRED"
        await reset(client, raw, view)
        assert not is_current(u.id, kind, token)
        assert snapshot(u.id, view)["chat"] == {}
        assert snapshot(u.id)["items"] == [("D0505", 1)]
        assert (await say(client, raw, "view cart", view))[1]["kind"] == "cart"
        assert "pending" not in snapshot(u.id, view)["chat"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["checkout", "budget"])
@pytest.mark.parametrize("cleanup", ["reset", "next_turn"])
async def test_expired_interrupted_view_cleans_exact_issued_offer(client, kind, cleanup):
    raw, u = actor(budget=119 if kind == "budget" else 5000)
    rid, view = uuid4().hex, uuid4().hex
    method, text, args, key = ("preview_order", "review", {}, "confirmation_id") if kind == "checkout" else (
        "add_to_cart", "add D0505", {"dish_id": "D0505"}, "budget_challenge",
    )
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw)
        admission = replay.reserve(raw, u, text, rid, None, view)
        # The request is deliberately left incomplete after a real local tool
        # response. No order confirmation is submitted.
        async with internal_mcp(raw, admission.lease) as session:
            result = await invoke(session, method, args)
        token = result[key]
        assert issued_receipt(u.id, rid, kind, token).status == "running"
        assert is_current(u.id, kind, token)
        with d.transaction() as db:
            db.get(d.Chat, admission.key).busy = d.now() - 1
        if cleanup == "reset":
            await reset(client, raw, view)
        else:
            assert (await say(client, raw, "view cart", view))[1]["kind"] == "cart"
        assert not is_current(u.id, kind, token)
        assert issued_receipt(u.id, rid, kind, token).status == "interrupted"
        assert snapshot(u.id)["items"] == [("D0505", 1)]
        assert "pending" not in snapshot(u.id, view)["chat"]
        retry = await say(client, raw, text, view, rid=rid)
        assert retry[0] == 409 and retry[1]["code"] in ("CHAT_STALE", "CHAT_RECOVERY_REQUIRED")
        assert snapshot(u.id)["items"] == [("D0505", 1)]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,tool,key", [("checkout", "preview_order", "confirmation_id"), ("budget", "add_to_cart", "budget_challenge")])
async def test_other_current_view_survives_interrupted_earlier_offer(client, monkeypatch, kind, tool, key):
    raw, u = actor(budget=119 if kind == "budget" else 5000)
    rid, old_view, new_view = uuid4().hex, uuid4().hex, uuid4().hex
    observed = []
    entered, release = asyncio.Event(), asyncio.Event()
    original = ag.Turn.tool

    async def lose(self, method, **kwargs):
        response = await original(self, method, **kwargs)
        if self.request_id == rid and method == tool and response.get(key):
            observed.append(response[key])
            entered.set()
            await release.wait()
            raise RuntimeError("synthetic response loss after other view proceeds")
        return response

    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw)
        prompt = "review" if kind == "checkout" else "add D0505"
        with monkeypatch.context() as patch:
            patch.setattr(ag.Turn, "tool", lose)
            first = asyncio.create_task(interrupted_response(client, raw, rid, old_view, prompt))
            try:
                await asyncio.wait_for(entered.wait(), 10)
                assert is_current(u.id, kind, observed[0])
                new_rid = uuid4().hex
                new_reply = await say(client, raw, prompt, new_view, rid=new_rid)
                assert new_reply[1]["kind"] == ("preview" if kind == "checkout" else "budget")
                pending = snapshot(u.id, new_view)["chat"]["pending"]
                new_token = pending["confirmation_id"] if kind == "checkout" else pending["args"]["budget_approval"]
                assert new_token != observed[0] and is_current(u.id, kind, new_token)
            finally:
                release.set()
            await asyncio.wait_for(first, 15)
        assert not is_current(u.id, kind, observed[0])
        await reset(client, raw, old_view)
        assert is_current(u.id, kind, new_token)
        assert await say(client, raw, prompt, new_view, rid=new_rid) == new_reply
        assert snapshot(u.id)["items"] == [("D0505", 1)]


@pytest.mark.asyncio
async def test_interrupted_review_cleanup_preserves_unrelated_current_preview(client):
    raw, u = actor()
    rid, view = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw)
        admission = replay.reserve(raw, u, "review", rid, None, view)
        async with internal_mcp(raw, admission.lease) as session:
            issued = await invoke(session, "preview_order")
        # A normal, separately obtained current cart preview replaces the
        # abandoned chat's preview. Cleanup must not clear this new preview.
        direct = await client.post("/api/orders/preview", headers=bearer(raw), json={})
        assert direct.status_code == 200
        current = direct.json()["confirmation_id"]
        assert current != issued["confirmation_id"]
        with d.transaction() as db:
            db.get(d.Chat, admission.key).busy = d.now() - 1
        await reset(client, raw, view)
        assert not is_current(u.id, "checkout", issued["confirmation_id"])
        assert is_current(u.id, "checkout", current)
        assert snapshot(u.id)["items"] == [("D0505", 1)]


@pytest.mark.asyncio
async def test_d46_upgrade_preserves_rows_without_fabricating_view_or_offer_digest(client):
    from alembic import command
    from alembic.config import Config

    from tests.conftest import ROOT

    raw, u = actor()
    view, rid = uuid4().hex, uuid4().hex
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw)
        admission = replay.reserve(raw, u, "review", rid, None, view)
        async with internal_mcp(raw, admission.lease) as session:
            result = await invoke(session, "preview_order")
        token = result["confirmation_id"]
        assert issued_receipt(u.id, rid, "checkout", token).status == "running"
        record_id = admission.request
        # Simulate an existing d46 database whose old receipt did not retain
        # view ownership or the issued digest. The sequential upgrade must
        # preserve row identity and never fabricate that missing association.
        command.downgrade(config, "d46b81e4a513")
        command.upgrade(config, "head")
        record, receipts = ledger(u.id, rid)
        assert record.id == record_id and record.chat_scope is None
        assert len(receipts) == 1 and receipts[0].capability_kind is None and receipts[0].capability_hash is None
        with d.transaction() as db:
            db.get(d.Chat, admission.key).busy = d.now() - 1
        await reset(client, raw, view)
        stale = await say(client, raw, "review", view, rid=rid)
        assert stale[0] == 409 and stale[1]["code"] == "CHAT_STALE"
        assert snapshot(u.id, view)["chat"] == {}
        assert snapshot(u.id)["items"] == [("D0505", 1)]
        # Unknown old issuance is not broadly revoked and never re-presented;
        # its existing short expiry remains in force. No redemption attempted.
        assert is_current(u.id, "checkout", token)
        with d.transaction(False) as db:
            assert db.get(d.Preview, d.digest(token)).expires <= d.now() + 300
        latest = await say(client, raw, "view cart", view)
        assert latest[1]["kind"] == "cart" and "pending" not in snapshot(u.id, view)["chat"]


@pytest.mark.asyncio
async def test_completed_chat_without_displayed_review_does_not_retain_offer(client, monkeypatch):
    raw, u = actor()
    rid, view = uuid4().hex, uuid4().hex
    observed = []
    original = ag.Turn.run

    async def complete_without_offer(self):
        answer = await original(self)
        if self.request_id == rid:
            assert answer["kind"] == "preview"
            observed.append(self.mem.pop("pending")["confirmation_id"])
            return {"kind": "answer", "text": "Cart updated. Review again when ready."}
        return answer

    async with a.app.router.lifespan_context(a.app):
        with monkeypatch.context() as patch:
            patch.setattr(ag.Turn, "run", complete_without_offer)
            response = await say(client, raw, "add D0505", view, rid=rid)
        assert response[1]["kind"] == "answer"
        assert issued_receipt(u.id, rid, "checkout", observed[0]).status == "done"
        assert not is_current(u.id, "checkout", observed[0])
        await reset(client, raw, view)
        assert "pending" not in snapshot(u.id, view)["chat"]
        assert snapshot(u.id)["items"] == [("D0505", 1)]


@pytest.mark.asyncio
async def test_normal_visible_review_retained_until_its_own_new_chat(client):
    raw, u = actor()
    rid, view = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        visible = await say(client, raw, "add D0505", view, rid=rid)
        pending = snapshot(u.id, view)["chat"]["pending"]
        token = pending["confirmation_id"]
        assert visible[1]["kind"] == "preview" and is_current(u.id, "checkout", token)
        assert issued_receipt(u.id, rid, "checkout", token).status == "done"
        assert await say(client, raw, "add D0505", view, rid=rid) == visible
        await reset(client, raw, uuid4().hex)
        assert is_current(u.id, "checkout", token)
        await reset(client, raw, view)
        assert not is_current(u.id, "checkout", token)
        assert "pending" not in snapshot(u.id, view)["chat"]
        assert snapshot(u.id)["items"] == [("D0505", 1)]
