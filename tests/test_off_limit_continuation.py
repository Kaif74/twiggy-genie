"""Actual HTTP/graph tests for OFF-only admitted literal order-limit continuation."""
from uuid import uuid4

import pytest

from genie import app as a
from genie import chat_replay as replay
from genie import conversation_runtime as runtime
from genie import db as d
from tests.conftest import bearer
from tests.test_api_mcp import web_user
from tests.test_food_declarations import basket, no_orders
from tests.test_smoke_memory_fixes import no_network_or_orders  # noqa: F401
from tests.test_visible_chat_scope import say, snapshot


def actor(budget=1500):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=budget)
    with d.transaction(False) as db:
        return raw, d.identify(db, raw).id


async def chat(client, raw, text, view, **kwargs):
    status, answer = await say(client, raw, text, view, **kwargs)
    assert status == 200, (status, answer)
    return answer


def persisted(state):
    return state["items"], state["cart_revision"], state["rules"]


@pytest.mark.parametrize("origin,scope,expected", [
    ("change my budget limit to 250", "for this order", 250),
    ("change my budget to ₹1,000", "this order only", 1000),
    ("Mera budget 500 kar do", "for this order", 500),
    ("मेरा बजट २५० रुपये कर दो।", "for this order", 250),
    ("change my budget limit to 0", "for this order", 0),
])
async def test_off_scope_answer_commits_original_amount_only(client, monkeypatch, origin, scope, expected):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
    async def forbidden(*args, **kwargs):
        raise AssertionError("OFF literal budget continuation must not invoke verified provider")
    monkeypatch.setattr(runtime, "propose", forbidden)
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        before = snapshot(uid, view)
        asked = await chat(client, raw, origin, view)
        assert asked["kind"] == "clarify" and "this order" in asked["text"] and "Profile" in asked["text"]
        assert persisted(snapshot(uid, view)) == persisted(before)
        rid = uuid4().hex
        answered = await chat(client, raw, scope, view, rid=rid)
        assert answered["kind"] == "cart" and answered["cart"]["order_limit"] == expected, answered
        assert answered["cart"]["owner_saved_budget"] == 1500 and answered["cart"]["items"] == []
        assert (await basket(client, raw))["revision"] == before["cart_revision"] + 1
        assert await chat(client, raw, scope, view, rid=rid) == answered
        result = await chat(client, raw, scope, view)
        assert result["kind"] == "clarify"
        assert (await basket(client, raw))["revision"] == before["cart_revision"] + 1
        await no_orders(client, raw)


@pytest.mark.parametrize("messages,expected", [
    (("set order limit", "250"), 250),
    (("change my budget limit", "for this order", "350"), 350),
    (("change my budget limit", "this order only", "₹1,000"), 1000),
    (("change my budget limit", "for this order", "0"), 0),
])
async def test_off_pending_missing_amount_and_scope(client, monkeypatch, messages, expected):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        before = snapshot(uid, view)
        for prompt in messages[:-1]:
            result = await chat(client, raw, prompt, view)
            assert result["kind"] == "clarify", result
            assert persisted(snapshot(uid, view)) == persisted(before)
        answer = await chat(client, raw, messages[-1], view)
        assert answer["kind"] == "cart" and answer["cart"]["order_limit"] == expected, answer
        assert answer["cart"]["owner_saved_budget"] == 1500
        assert (await basket(client, raw))["revision"] == before["cart_revision"] + 1
        await no_orders(client, raw)


@pytest.mark.parametrize("origin,answer,expected", [
    ("raise my budget by 100", "for this order", 500),
    ("lower my budget by 50", "for this order", 350),
    ("raise order limit by", "100", None),  # unsupported missing relation remains clarify
])
async def test_off_relative_uses_current_explicit_cap_not_saved_budget(client, monkeypatch, origin, answer, expected):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        assert (await chat(client, raw, "set limit 400", view))["kind"] == "cart"
        before = snapshot(uid, view)
        assert (await chat(client, raw, origin, view))["kind"] == "clarify"
        assert persisted(snapshot(uid, view)) == persisted(before)
        result = await chat(client, raw, answer, view)
        c = await basket(client, raw)
        if expected is None:
            assert result["kind"] == "clarify" and c["order_limit"] == 400
        else:
            assert result["kind"] == "cart" and c["order_limit"] == expected, result
        assert c["owner_saved_budget"] == 1500
        await no_orders(client, raw)


@pytest.mark.parametrize("answer", [
    "yes", "yes please", "haan ji", "for this order?", "?for this order",
    "for this order and add dosa", "don't set it for this order",
    "if I say for this order", "for future orders", "for search budget",
])
async def test_off_rejects_nonliteral_conflicting_or_generic_scope_answer(client, monkeypatch, answer):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "change my budget limit to 250", view)
        before = snapshot(uid, view)
        await chat(client, raw, answer, view)
        assert persisted(snapshot(uid, view)) == persisted(before), answer
        await chat(client, raw, "for this order", view)
        assert persisted(snapshot(uid, view)) == persisted(before)
        assert (await basket(client, raw))["owner_saved_budget"] == 1500
        await no_orders(client, raw)


@pytest.mark.parametrize("answer", ["250?", "?250", "-250", "$250", "250.5", "1,2,3", "250 and add dosa", "yes", "250 or 300"])
async def test_off_rejects_nonliteral_amount_answers(client, monkeypatch, answer):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "set order limit", view)
        before = snapshot(uid, view)
        await chat(client, raw, answer, view)
        assert persisted(snapshot(uid, view)) == persisted(before), answer
        await chat(client, raw, "250", view)
        assert persisted(snapshot(uid, view)) == persisted(before)
        await no_orders(client, raw)


@pytest.mark.parametrize("origin", [
    "change my budget limit to 250?", "?change my budget limit to 250",
    "don't change my budget limit to 250", "if I change my budget limit to 250",
    "change my budget limit to -250", "change my budget limit to $250",
])
async def test_off_invalid_origin_never_grants_later_scope_write(client, monkeypatch, origin):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        before = snapshot(uid, view)
        await chat(client, raw, origin, view)
        await chat(client, raw, "for this order", view)
        assert persisted(snapshot(uid, view)) == persisted(before), origin
        await no_orders(client, raw)

async def test_off_scope_binding_other_actor_and_view(client, monkeypatch):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
    raw, uid = actor()
    second, second_uid = actor()
    view, other = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        first = await chat(client, raw, "change my budget limit to 250", view)
        assert first["kind"] == "clarify"
        before = snapshot(uid, view)
        assert before["chat"]["literal_limit_question"]["requested_field"] == "scope"
        assert (await chat(client, raw, "for this order", other))["kind"] == "clarify"
        assert (await chat(client, second, "for this order", view))["kind"] == "clarify"
        assert persisted(snapshot(uid, view)) == persisted(before)
        assert (await basket(client, second))["order_limit"] is None
        accepted = await chat(client, raw, "for this order", view)
        assert accepted["kind"] == "cart" and accepted["cart"]["order_limit"] == 250
        assert snapshot(second_uid, view)["rules"] == {}
        await no_orders(client, raw)


@pytest.mark.parametrize("interruption", ["cart_revision", "new_chat", "unrelated", "expiry", "verified", "full"])
async def test_off_pending_stale_reset_interruption_and_mode_change(client, monkeypatch, interruption):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "change my budget limit to 250", view)
        assert snapshot(uid, view)["chat"].get("literal_limit_question")
        if interruption == "cart_revision":
            r = await client.post("/api/cart/items", headers=bearer(raw), json={"dish_id":"D0001"})
            assert r.status_code == 200
        elif interruption == "new_chat":
            r = await client.post("/api/chat/reset", headers=bearer(raw), json={"view_id":view})
            assert r.status_code == 200
        elif interruption == "unrelated":
            await chat(client, raw, "show desserts under 250", view)
        elif interruption == "expiry":
            original = d.now
            monkeypatch.setattr(d, "now", lambda: original() + 301)
        else:
            monkeypatch.setenv("GENIE_CONVERSATION_MODE", interruption)
        before = snapshot(uid, view)
        answer = await chat(client, raw, "for this order", view)
        assert answer["kind"] == "clarify", answer
        assert persisted(snapshot(uid, view)) == persisted(before)
        assert not snapshot(uid, view)["chat"].get("literal_limit_question")
        monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
        await chat(client, raw, "for this order", view)
        assert persisted(snapshot(uid, view)) == persisted(before)
        await no_orders(client, raw)


@pytest.mark.parametrize("forgery", ["text", "recomputed_payload", "actor", "view", "generation", "cart_revision", "request", "expiry"])
async def test_off_forged_cached_question_not_authority(client, monkeypatch, forgery):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "change my budget limit to 250", view)
        before = snapshot(uid, view)
        with d.transaction() as db:
            row = db.get(d.Chat, replay.scope_key(uid, uid, view))
            state = dict(row.state)
            question = dict(state["literal_limit_question"])
            origin = dict(question["origin"])
            if forgery in ("text", "recomputed_payload"):
                origin["text"] = "change my budget limit to 9999"
                if forgery == "recomputed_payload":
                    origin["payload"] = replay.hash_object([origin["text"], uid, view, None])
            elif forgery == "actor":
                question["actor"] = "different-owner"
            elif forgery == "view":
                question["scope_key"] = "f" * 64
            elif forgery == "generation":
                question["generation"] += 1
            elif forgery == "cart_revision":
                question["revision"] += 1
            elif forgery == "request":
                origin["request"] = "a" * 64
            else:
                question["issued_at"] += 1
                question["expires_at"] += 1
            question["origin"] = origin
            state["literal_limit_question"] = question
            row.state = state
        denied = await chat(client, raw, "for this order", view)
        assert denied["kind"] == "clarify" and persisted(snapshot(uid, view)) == persisted(before)
        assert (await basket(client, raw))["owner_saved_budget"] == 1500
        await no_orders(client, raw)


async def test_off_question_revokes_financial_quote_and_fresh_command_overrides(client, monkeypatch):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        assert (await chat(client, raw, "add D0001", view))["kind"] == "preview"
        assert (await chat(client, raw, "change my budget limit to 250", view))["kind"] == "clarify"
        with d.transaction(False) as db:
            quotes = list(db.scalars(d.select(d.Preview).where(d.Preview.owner == uid)))
            assert quotes and all(x.stage == "stale" for x in quotes)
        before = snapshot(uid, view)
        await chat(client, raw, "yes", view)
        assert persisted(snapshot(uid, view)) == persisted(before)
        await chat(client, raw, "change my budget limit to 250", view)
        assert (await chat(client, raw, "set limit 600", view))["kind"] == "cart"
        c = await basket(client, raw)
        assert c["order_limit"] == 600 and c["owner_saved_budget"] == 1500
        await chat(client, raw, "for this order", view)
        assert await basket(client, raw) == c
        await no_orders(client, raw)


async def test_off_relative_pending_requires_explicit_existing_order_cap(client, monkeypatch):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "raise my budget by 100", view)
        before = snapshot(uid, view)
        answer = await chat(client, raw, "for this order", view)
        assert answer["kind"] == "clarify" and "no separate limit" in answer["text"]
        assert persisted(snapshot(uid, view)) == persisted(before)
        assert (await basket(client, raw))["owner_saved_budget"] == 1500
        await no_orders(client, raw)


@pytest.mark.parametrize("mode", ["verified", "full"])
async def test_active_verified_question_unchanged_and_separate(client, monkeypatch, mode):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-test-key")
    monkeypatch.setenv("DEEPSEEK_MODEL", "synthetic-test")
    calls = []
    async def proposal(body, usage, user_id, config, decode):
        text = body["messages"][-1]["content"]
        calls.append(text)
        return runtime.Interpretation(operation="budget_change", subject="", value=250 if len(calls)==1 else 0)
    monkeypatch.setattr(runtime, "request_tool", proposal)
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        first = await chat(client, raw, "change my budget limit to 250", view)
        assert first["usage"]["conversation_path"] == "limit_question", first
        memory = snapshot(uid, view)["chat"]
        assert memory["limit_question"] and "literal_limit_question" not in memory
        answer = await chat(client, raw, "for this order", view)
        assert answer["usage"]["conversation_path"] == "verified_limit", answer
        assert answer["cart"]["order_limit"] == 250 and answer["cart"]["owner_saved_budget"] == 1500
        assert calls == ["change my budget limit to 250","for this order"]
        await no_orders(client, raw)


async def test_off_configured_provider_stays_unused(client, monkeypatch):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-test-key")
    monkeypatch.setenv("DEEPSEEK_MODEL", "synthetic-test")
    async def forbidden(*args, **kwargs):
        raise AssertionError("OFF literal budget path must not invoke provider")
    monkeypatch.setattr(runtime, "request_tool", forbidden)
    monkeypatch.setattr(runtime, "propose", forbidden)
    raw, _ = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "change my budget limit to 250", view)
        answer = await chat(client, raw, "for this order", view)
        assert answer["cart"]["order_limit"] == 250
        await no_orders(client, raw)


async def test_off_group_scope_does_not_grant_personal_continuation(client, monkeypatch):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
    host, host_uid = actor()
    guest, guest_uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        r = await client.post("/api/groups", headers=bearer(host), json={})
        group = r.json()
        assert r.status_code == 200
        r = await client.post("/api/groups/join", headers=bearer(guest), json={"invite":group["invite"]})
        assert r.status_code == 200
        cid = group["cart_id"]
        before = snapshot(host_uid, view, cid)
        for raw, uid in ((host,host_uid),(guest,guest_uid)):
            await chat(client, raw, "change my budget limit to 250", view, cid=cid)
            assert not snapshot(uid, view, cid)["chat"].get("literal_limit_question")
            await chat(client, raw, "for this order", view, cid=cid)
            assert persisted(snapshot(host_uid, view, cid)) == persisted(before)
        result = await chat(client, host, "set group limit to 300", view, cid=cid)
        assert result["kind"] == "cart" and result["cart"]["order_limit"] == 300
        denied = await chat(client, guest, "set group limit to 400", view, cid=cid)
        assert denied["kind"] == "blocked"
        assert snapshot(host_uid, view, cid)["rules"]["max_total"] == 300
        await no_orders(client, host)
