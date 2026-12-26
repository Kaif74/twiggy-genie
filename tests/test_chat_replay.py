"""Durable request/receipt tests through the actual web and MCP adapters.

Default: isolated SQLite. For the same cases on a *fresh* PostgreSQL test DB:
TWIGGY_REPLAY_TEST_POSTGRES=postgresql://localhost/twiggy_replay_test pytest -q tests/test_chat_replay.py
No valid order confirmation or external model call occurs in this suite.
"""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from threading import Barrier, Event
from uuid import uuid4

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from genie import agent as ag
from genie import app as a
from genie import chat_replay as replay
from genie import db as d
from tests.conftest import BASE_URL, bearer
from tests.test_api_mcp import web_user

A = "D0505"
B = "D0522"


def actor(**kwargs):
    raw, _ = web_user(city="Delhi", **kwargs)
    with d.transaction(False) as db:
        return raw, d.identify(db, raw)


def state(uid, cid=None):
    cid = cid or uid
    with d.transaction(False) as db:
        c = db.get(d.Cart, cid)
        chat = db.get(d.Chat, replay.scope_key(uid, cid))
        lines = db.scalars(d.select(d.Line).where(d.Line.cart == cid)).all()
        assert not db.scalar(d.select(d.func.count()).select_from(d.Order))
        return {
            "lines": sorted((row.dish, row.quantity) for row in lines),
            "rules": c.rules,
            "challenge": c.challenge,
            "cart_revision": c.revision,
            "state": chat.state if chat else {},
            "generation": chat.generation if chat else 0,
            "revision": chat.revision if chat else 0,
            "preferences": db.get(d.User, uid).preferences,
        }


def ledger(uid, rid, cid=None):
    with d.transaction(False) as db:
        req = db.get(d.ChatRequest, replay.request_key(uid, cid or uid, rid))
        assert req is not None
        receipts = db.scalars(d.select(d.ChatActionReceipt).where(d.ChatActionReceipt.request == req.id)).all()
        return req, receipts


async def chat(client, raw, text, rid=None, cid=None):
    body = {"text": text, "request_id": rid or uuid4().hex}
    if cid is not None:
        body["cart_id"] = cid
    response = await client.post("/api/chat", json=body, headers=bearer(raw))
    if response.status_code != 200:
        return response.status_code, response.json()
    events = [json.loads(line) for line in response.text.splitlines() if line]
    return 200, next((e["done"] for e in events if "done" in e), events[-1])


async def reset(client, raw, cid=None):
    response = await client.post("/api/chat/reset", headers=bearer(raw), json={"cart_id": cid} if cid else {})
    assert response.status_code == 200, response.text


def expire(uid, cid=None):
    with d.transaction() as db:
        db.get(d.Chat, replay.scope_key(uid, cid or uid)).busy = d.now() - 1


@asynccontextmanager
async def internal_mcp(raw, lease=None):
    headers = bearer(raw)
    if lease is not None:
        headers[replay.HEADER] = lease
    async with (
        httpx.AsyncClient(transport=httpx.ASGITransport(app=a.app), headers=headers, timeout=10) as http,
        streamable_http_client(BASE_URL + "/mcp", http_client=http) as (rd, wr, _),
        ClientSession(rd, wr) as session,
    ):
        await session.initialize()
        yield session


async def invoke(session, method, args=None):
    r = await session.call_tool(method, args or {})
    assert not r.isError, r
    return r.structuredContent


@pytest.mark.asyncio
async def test_same_id_payload_binding_personal_alias_and_newer_state(client):
    raw, user = actor()
    rid = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        code, original = await chat(client, raw, "add " + A, rid)
        assert code == 200 and original["kind"] == "preview"
        assert state(user.id)["lines"] == [(A, 1)]
        assert await chat(client, raw, "add " + A, rid, user.id) == (200, original)
        changed = await chat(client, raw, "add " + B, rid, user.id)
        assert changed[0] == 409 and changed[1]["code"] == "REQUEST_ID_CONFLICT"
        record, receipts = ledger(user.id, rid)
        assert record.status == "done" and record.lease is None
        assert {r.operation for r in receipts} == {"change", "preview"}
        assert all(len(r.payload_hash) == 64 for r in receipts)
        assert len(record.payload_hash) == 64
        token = state(user.id)["state"]["pending"]["confirmation_id"]
        assert token not in json.dumps(record.reply)
        old = await chat(client, raw, "no")
        assert old[0] == 200
        newer = await chat(client, raw, "review")
        assert newer[1]["kind"] == "preview"
        before = state(user.id)
        stale = await chat(client, raw, "add " + A, rid)
        assert stale[0] == 409 and stale[1]["code"] == "CHAT_STALE"
        assert state(user.id) == before
        assert ledger(user.id, rid)[0].reply is None
        await reset(client, raw, user.id)
        after = state(user.id)
        assert after["generation"] > before["generation"] and after["revision"] > before["revision"]
        reset_replay = await chat(client, raw, "add " + A, rid)
        assert reset_replay[0] == 409 and reset_replay[1]["code"] == "CHAT_STALE"
        assert state(user.id) == after
        assert state(user.id)["lines"] == [(A, 1)]


@pytest.mark.asyncio
async def test_atomic_action_rollback_if_receipt_not_written(client, monkeypatch):
    raw, user = actor()
    rid = uuid4().hex
    original = replay.after_action

    def fail(db, record, operation, marker, outcome="OK"):
        if operation == "change":
            raise RuntimeError("synthetic failure before receipt commit")
        return original(db, record, operation, marker, outcome)

    async with a.app.router.lifespan_context(a.app):
        with monkeypatch.context() as patch:
            patch.setattr(replay, "after_action", fail)
            await chat(client, raw, "add " + A, rid)
        assert state(user.id)["lines"] == []
        assert ledger(user.id, rid)[1] == []
        code, body = await chat(client, raw, "add " + A, rid)
        # A graph may have handled the tool failure as a blocked reply; either
        # completed safe replay or typed recovery is acceptable, never replay.
        assert code == 409 or body["kind"] == "blocked"
        assert not state(user.id)["lines"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["before_review", "lost_tool_reply"])
async def test_postcommit_error_replay_and_mismatched_payload(client, monkeypatch, fault):
    raw, user = actor()
    rid = uuid4().hex
    original_tool = ag.Turn.tool

    async def fail_review(self, *args):
        raise RuntimeError("synthetic post-commit response failure")

    async def fail_tool(self, method, **kwargs):
        result = await original_tool(self, method, **kwargs)
        if method == "add_to_cart" and result["ok"]:
            raise RuntimeError("synthetic lost tool response")
        return result

    async with a.app.router.lifespan_context(a.app):
        with monkeypatch.context() as patch:
            if fault == "before_review":
                patch.setattr(ag.Turn, "review", fail_review)
            else:
                patch.setattr(ag.Turn, "tool", fail_tool)
            response = await chat(client, raw, "add " + A, rid)
        assert response[1]["code"] == "CHAT_RECOVERY_REQUIRED"
        assert state(user.id)["lines"] == [(A, 1)]
        record, receipts = ledger(user.id, rid)
        assert record.status == "interrupted" and record.lease is None
        assert [r.operation for r in receipts] == ["change"]
        before = state(user.id)
        exact = await chat(client, raw, "add " + A, rid, user.id)
        assert exact[0] == 409 and exact[1]["code"] == "CHAT_RECOVERY_REQUIRED"
        assert exact[1]["actions_recorded"] == 1
        changed = await chat(client, raw, "add " + B, rid)
        assert changed[0] == 409 and changed[1]["code"] == "REQUEST_ID_CONFLICT"
        assert state(user.id) == before


@pytest.mark.asyncio
async def test_cancelled_after_commit_is_recoverable(client, monkeypatch):
    raw, user = actor()
    entered = asyncio.Event()
    rid = uuid4().hex

    async def wait_review(self, *args):
        entered.set()
        await asyncio.Event().wait()

    async with a.app.router.lifespan_context(a.app):
        with monkeypatch.context() as patch:
            patch.setattr(ag.Turn, "review", wait_review)
            task = asyncio.create_task(ag.conversation(raw, user, "add " + A, rid, app=a.app, base=BASE_URL))
            await asyncio.wait_for(entered.wait(), 10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert state(user.id)["lines"] == [(A, 1)]
        record, receipts = ledger(user.id, rid)
        assert record.status == "interrupted" and [r.operation for r in receipts] == ["change"]
        response = await chat(client, raw, "add " + A, rid)
        assert response[0] == 409 and response[1]["code"] == "CHAT_RECOVERY_REQUIRED"
        assert state(user.id)["lines"] == [(A, 1)]


@pytest.mark.asyncio
async def test_abrupt_worker_death_and_forged_internal_lease(client):
    raw, user = actor()
    rid = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        # Simulate process death *after* MCP's real transaction returns: no
        # finish/cancellation handler ever runs. No model or order involved.
        admission = replay.reserve(raw, user, "add " + A, rid, None)
        async with internal_mcp(raw, admission.lease) as session:
            first = await invoke(session, "add_to_cart", {"dish_id": A})
            assert first["ok"]
            again = await invoke(session, "add_to_cart", {"dish_id": A})
            assert not again["ok"] and again["code"] == "CHAT_RECOVERY_REQUIRED"
        assert ledger(user.id, rid)[0].status == "running"
        assert state(user.id)["lines"] == [(A, 1)]
        running = await chat(client, raw, "add " + A, rid)
        assert running[0] == 409 and running[1]["code"] == "BUSY"
        expire(user.id)
        expired = await chat(client, raw, "add " + A, rid)
        assert expired[0] == 409 and expired[1]["code"] == "CHAT_RECOVERY_REQUIRED"
        assert expired[1]["actions_recorded"] == 1
        await reset(client, raw)
        new = await chat(client, raw, "view cart")
        assert new[1]["kind"] == "cart"
        before = state(user.id)
        async with internal_mcp(raw, admission.lease) as session:
            stale = await invoke(session, "add_to_cart", {"dish_id": A})
            assert not stale["ok"] and stale["code"] == "CHAT_STALE"
        async with internal_mcp(raw, "forged") as session:
            forged = await invoke(session, "add_to_cart", {"dish_id": A})
            assert not forged["ok"] and forged["code"] == "CHAT_STALE"
        assert state(user.id) == before
        assert not replay.complete(admission, {"unsafe": True}, {"text": "late", "kind": "answer"}, raw)
        assert state(user.id) == before
        # Independent public MCP clients can still perform authorized cart edits.
        async with internal_mcp(raw) as session:
            direct = await invoke(session, "add_to_cart", {"dish_id": A})
            assert direct["ok"]
        assert state(user.id)["lines"] == [(A, 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["add " + A, "remember I prefer spicy", "I cannot eat dairy"])
async def test_old_worker_cannot_mutate_after_reset(client, monkeypatch, message):
    raw, user = actor()
    rid = uuid4().hex
    entered, release = asyncio.Event(), asyncio.Event()
    original = ag.Turn.run

    async def delayed(self):
        if self.request_id == rid:
            entered.set()
            await release.wait()
        return await original(self)

    async with a.app.router.lifespan_context(a.app):
        with monkeypatch.context() as patch:
            patch.setattr(ag.Turn, "run", delayed)
            task = asyncio.create_task(chat(client, raw, message, rid))
            try:
                await asyncio.wait_for(entered.wait(), 10)
                expire(user.id)
                await reset(client, raw)
                await chat(client, raw, "view cart")
                before = state(user.id)
            finally:
                release.set()
            old = await asyncio.wait_for(task, 10)
        assert old[1]["code"] == "CHAT_STALE"
        assert state(user.id) == before
        assert state(user.id)["lines"] == []
        assert ledger(user.id, rid)[1] == []


@pytest.mark.asyncio
async def test_direct_cart_change_invalidates_pending_worker_and_replay(client, monkeypatch):
    raw, user = actor()
    rid = uuid4().hex
    entered, release = asyncio.Event(), asyncio.Event()
    original = ag.Turn.run

    async def delayed(self):
        if self.request_id == rid:
            entered.set()
            await release.wait()
        return await original(self)

    async with a.app.router.lifespan_context(a.app):
        with monkeypatch.context() as patch:
            patch.setattr(ag.Turn, "run", delayed)
            task = asyncio.create_task(chat(client, raw, "add " + A, rid))
            try:
                await asyncio.wait_for(entered.wait(), 10)
                direct = await client.post("/api/cart/items", headers=bearer(raw), json={"dish_id": B})
                assert direct.status_code == 200
            finally:
                release.set()
            old = await asyncio.wait_for(task, 10)
        assert old[1]["code"] == "CHAT_STALE"
        assert state(user.id)["lines"] == [(B, 1)]


@pytest.mark.asyncio
async def test_budget_challenge_receipt_and_expiry_without_mutation(client):
    raw, user = actor(budget=120)
    async with a.app.router.lifespan_context(a.app):
        assert (await chat(client, raw, "add " + A))[1]["kind"] == "preview"
        previous_token = state(user.id)["state"]["pending"]["confirmation_id"]
        rid = uuid4().hex
        code, offer = await chat(client, raw, "add " + A, rid)
        assert code == 200 and offer["kind"] == "budget"
        record, receipts = ledger(user.id, rid)
        assert record.status == "done" and len(receipts) == 2
        assert {r.operation: r.outcome for r in receipts} == {
            "revoke_chat_capability": "OK", "change": "BUDGET_APPROVAL_REQUIRED",
        }
        with d.transaction(False) as db:
            assert db.get(d.Preview, d.digest(previous_token)).stage == "stale"
        before = state(user.id)
        assert await chat(client, raw, "add " + A, rid) == (200, offer)
        assert state(user.id) == before
        assert len(ledger(user.id, rid)[1]) == 2
        with d.transaction() as db:
            db.get(d.ChatRequest, record.id).reply_expires = d.now() - 1
        stale = await chat(client, raw, "add " + A, rid)
        assert stale[0] == 409 and stale[1]["code"] == "CHAT_STALE"
        assert ledger(user.id, rid)[0].reply is None
        assert state(user.id) == before


@pytest.mark.asyncio
async def test_group_and_actor_request_scope_isolation(client):
    raw, host = actor()
    other, guest = actor()
    outsider, _ = actor()
    rid = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        g = await client.post("/api/groups", headers=bearer(raw), json={})
        assert g.status_code == 200
        cid, invite = g.json()["cart_id"], g.json()["invite"]
        j = await client.post("/api/groups/join", headers=bearer(other), json={"invite": invite})
        assert j.status_code == 200
        assert (await chat(client, raw, "view cart", rid))[0] == 200
        assert (await chat(client, raw, "view cart", rid, cid))[0] == 200
        assert (await chat(client, other, "view cart", rid, cid))[0] == 200
        assert (await chat(client, outsider, "view cart", rid, cid))[0] == 404
        assert ledger(host.id, rid)[0].cart != ledger(host.id, rid, cid)[0].cart
        assert ledger(host.id, rid, cid)[0].owner != ledger(guest.id, rid, cid)[0].owner
        await reset(client, raw, cid)
        assert (await chat(client, raw, "view cart", rid))[0] == 200
        assert (await chat(client, other, "view cart", rid, cid))[0] == 200
        assert (await chat(client, raw, "view cart", rid, cid))[0] == 409


def test_database_concurrent_reservation_serialization():
    raw, user = actor()
    rid = uuid4().hex
    barrier = Barrier(3, timeout=10)

    def reserve(text):
        barrier.wait()
        return replay.reserve(raw, user, text, rid, None)

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = [pool.submit(reserve, text) for text in ("add " + A, "add " + A, "add " + B)]
        results = [f.result(timeout=15) for f in results]
    assert len([r for r in results if isinstance(r, replay.Admission)]) == 1
    assert len([r for r in results if isinstance(r, d.Problem)]) == 2
    assert all(r.body["code"] in ("BUSY", "REQUEST_ID_CONFLICT") for r in results if isinstance(r, d.Problem))
    record, receipts = ledger(user.id, rid)
    assert record.status == "running" and not receipts and not state(user.id)["lines"]


@pytest.mark.asyncio
async def test_revoked_token_fences_running_preference_and_cart_write(client, monkeypatch):
    raw, user = actor()
    rid = uuid4().hex
    entered, release = asyncio.Event(), asyncio.Event()
    original = ag.Turn.run

    async def delayed(self):
        if self.request_id == rid:
            entered.set()
            await release.wait()
        return await original(self)

    async with a.app.router.lifespan_context(a.app):
        with monkeypatch.context() as patch:
            patch.setattr(ag.Turn, "run", delayed)
            task = asyncio.create_task(chat(client, raw, "remember spicy", rid))
            try:
                await asyncio.wait_for(entered.wait(), 10)
                before = state(user.id)
                logout = await client.post("/api/auth/logout", headers=bearer(raw))
                assert logout.status_code == 200
            finally:
                release.set()
            old = await asyncio.wait_for(task, 10)
        assert old[1]["code"] == "CHAT_STALE"
        after = state(user.id)
        assert after["preferences"] == before["preferences"]
        assert after["lines"] == before["lines"] == []
        assert ledger(user.id, rid)[1] == []
        assert (await chat(client, raw, "view cart"))[0] == 401


def test_legacy_migration_preserves_last_request_tombstone_and_cart():
    # Exercise the real additive migration on populated legacy tables, on
    # SQLite and opt-in PostgreSQL. Only synthetic data exists in this DB.
    import sqlalchemy as sa
    from alembic import command
    from alembic.config import Config

    from genie import commerce as co
    from tests.conftest import ROOT

    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    raw, user = actor()
    with d.transaction() as db:
        co.change(db, d.identify(db, raw), dish_id=A)
    command.downgrade(config, "cd331e751a02")
    try:
        legacy = sa.Table("conversations", sa.MetaData(), autoload_with=d.engine)
        with d.transaction() as db:
            db.execute(legacy.insert(), [
                {"id": d.digest(user.id + "|None"), "owner": user.id,
                 "state": {"pending": {"args": {"confirmation_id": "synthetic"}}},
                 "busy": d.now() + 90, "revision": 3, "last_id": "legacy-last-0001",
                 "reply": {"text": "old visible reply"}},
                {"id": d.digest(user.id + "|" + user.id), "owner": user.id,
                 "state": {}, "busy": 0, "revision": 1, "last_id": "legacy-last-0002",
                 "reply": {}},
            ])
    finally:
        command.upgrade(config, "head")
    for rid in ("legacy-last-0001", "legacy-last-0002"):
        record, receipts = ledger(user.id, rid)
        assert record.status == "expired" and record.reply is None and not receipts
        resolved = replay.reserve(raw, user, "add " + A, rid, None)
        assert isinstance(resolved, d.Problem) and resolved.body["code"] == "CHAT_STALE"
    assert state(user.id)["state"] == {} and state(user.id)["lines"] == [(A, 1)]


@pytest.mark.asyncio
async def test_old_stream_does_not_emit_done_after_new_generation(client, monkeypatch):
    raw, user = actor()
    entered, release = asyncio.Event(), asyncio.Event()
    original = ag.emit_text

    async def held(reply, queue):
        if not entered.is_set():
            entered.set()
            await release.wait()
        return await original(reply, queue)

    async with a.app.router.lifespan_context(a.app):
        with monkeypatch.context() as patch:
            patch.setattr(ag, "emit_text", held)
            old = asyncio.create_task(chat(client, raw, "view cart"))
            try:
                await asyncio.wait_for(entered.wait(), 10)
                await reset(client, raw)
                latest = await chat(client, raw, "view cart")
                assert latest[1]["kind"] == "cart"
                before = state(user.id)
            finally:
                release.set()
            delayed = await asyncio.wait_for(old, 10)
        assert delayed[1]["code"] == "CHAT_STALE"
        assert "kind" not in delayed[1]
        assert state(user.id) == before


def test_mutation_and_reset_have_atomic_transaction_order(monkeypatch):
    from genie import commerce as co
    from genie import tools as t

    raw, user = actor()
    rid = uuid4().hex
    admission = replay.reserve(raw, user, "add " + A, rid, None)
    entered, release, resetting = Event(), Event(), Event()
    original = replay.after_action
    start = d.now()

    def held(db, record, operation, marker, outcome="OK"):
        if operation == "change":
            entered.set()
            assert release.wait(10), "test release was not delivered"
        return original(db, record, operation, marker, outcome)

    def write():
        handle = replay.lease_header.set(admission.lease)
        try:
            return t.execute(raw, co.change, {"dish_id": A})
        finally:
            replay.lease_header.reset(handle)

    def reset_scope():
        resetting.set()
        with d.transaction() as db:
            replay.reset(db, d.identify(db, raw), None, raw)

    with ThreadPoolExecutor(max_workers=2) as pool, monkeypatch.context() as patch:
        patch.setattr(replay, "after_action", held)
        old = pool.submit(write)
        try:
            assert entered.wait(10)
            # Lease expires while the mutation already holds the cart lock.
            patch.setattr(d, "now", lambda: start + replay.LEASE_SECONDS + 1)
            fresh = pool.submit(reset_scope)
            assert resetting.wait(5)
            assert not fresh.done()
        finally:
            release.set()
        assert old.result(timeout=15)["ok"]
        fresh.result(timeout=15)
    # The mutation linearized before reset, not after. Its receipt survived.
    assert state(user.id)["lines"] == [(A, 1)]
    record, receipts = ledger(user.id, rid)
    assert record.status == "interrupted" and len(receipts) == 1
    assert state(user.id)["generation"] == admission.generation + 1
    assert not replay.complete(admission, {}, {"kind": "answer", "text": "old"}, raw)


@pytest.mark.asyncio
async def test_group_profile_update_and_chat_preferences_same_cart_no_deadlock(client, monkeypatch):
    raw, user = actor()
    host_raw, host = actor()
    group = await client.post("/api/groups", headers=bearer(host_raw), json={})
    cid, invite = group.json()["cart_id"], group.json()["invite"]
    joined = await client.post("/api/groups/join", headers=bearer(raw), json={"invite": invite})
    assert joined.status_code == 200
    added = await client.post("/api/cart/items", headers=bearer(host_raw), json={"cart_id": cid, "dish_id": A})
    assert added.status_code == 200
    quote = await client.post("/api/orders/preview", headers=bearer(host_raw), json={"cart_id": cid})
    assert quote.status_code == 200 and quote.json()["confirmation_id"]
    qid = d.digest(quote.json()["confirmation_id"])
    before = state(user.id, cid)
    rid = uuid4().hex
    admission = replay.reserve(raw, user, "remember spicy", rid, cid)
    arrived, release = Event(), Event()
    original = replay.guard

    def held(*args, **kwargs):
        record = original(*args, **kwargs)
        arrived.set()
        assert release.wait(10)
        return record

    # Exercise the actual in-process chat preference route in a separate
    # worker, paused between cart admission and user-row lock. A simultaneous
    # real REST profile update used to take user then cart (reverse order).
    def prefer():
        turn = ag.Turn(None, user, "remember spicy", {}, cid, rid, None, False, raw=raw, admission=admission)
        return asyncio.run(turn.route({}))

    with monkeypatch.context() as patch:
        patch.setattr(replay, "guard", held)
        old = asyncio.create_task(asyncio.to_thread(prefer))
        try:
            assert await asyncio.to_thread(arrived.wait, 10)
            change = asyncio.create_task(client.patch(
                "/api/me", headers=bearer(raw), json={"profile": {**user.profile, "budget": 4000}}
            ))
            # Allow the update to reach its lock while the chat writer is held.
            await asyncio.sleep(0.1)
            assert not change.done()
        finally:
            release.set()
        pref, response = await asyncio.wait_for(asyncio.gather(old, change), 15)
    assert pref["result"]["kind"] == "memory"
    assert response.status_code == 200, response.text
    after = state(user.id, cid)
    assert after["preferences"]["spice"] == "spicy"
    assert after["cart_revision"] > before["cart_revision"]
    assert after["lines"] == [(A, 1)]
    assert state(host.id, cid)["preferences"] == {}
    with d.transaction(False) as db:
        assert db.get(d.Preview, qid).stage == "stale"
        assert db.get(d.User, user.id).profile["budget"] == 4000
    assert not replay.complete(admission, {}, {"kind": "memory", "text": "old"}, raw)
    assert len(ledger(user.id, rid, cid)[1]) == 1
