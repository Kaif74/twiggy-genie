"""Regression for ordinary greetings and exact clear-cart request/confirmation.

The actual ASGI HTTP endpoint executes the production graph/commerce engine,
with a disposable database. Network and placement/cancellation are denied.
"""
from uuid import uuid4

import pytest

from genie import agent, browse
from genie import app as a
from genie import conversation_runtime as runtime
from genie import db as d
from tests.conftest import bearer
from tests.test_api_mcp import web_user
from tests.test_smoke_memory_fixes import no_network_or_orders  # noqa: F401
from tests.test_visible_chat_scope import say, snapshot


def actor(city="Bengaluru", diet="veg", budget=1500):
    raw, _ = web_user(city=city, diet=diet, budget=budget)
    with d.transaction(False) as db:
        return raw, d.identify(db, raw).id


async def chat(client, raw, text, view, **kwargs):
    status, answer = await say(client, raw, text, view, **kwargs)
    assert status == 200, (status, answer)
    return answer


async def rest_add(client, raw, dish, cid=None):
    body = {"dish_id": dish}
    if cid:
        body["cart_id"] = cid
    response = await client.post("/api/cart/items", headers=bearer(raw), json=body)
    assert response.status_code == 200 and response.json()["ok"], response.text


async def seed_cart(client, raw, two=True):
    await rest_add(client, raw, "D0001")
    if two:
        await rest_add(client, raw, "D0005")
    response = await client.post(
        "/api/cart/items", headers=bearer(raw), json={
            "operation": "restrict", "constraints": {"diet": "veg", "allergens": ["peanut"], "max_total": 1000},
        },
    )
    assert response.status_code == 200 and response.json()["ok"], response.text


def durable(state):
    return state["items"], state["cart_revision"], state["rules"]


def latest_quote(uid):
    with d.transaction(False) as db:
        return db.scalar(d.select(d.Preview).where(d.Preview.owner == uid).order_by(d.Preview.expires.desc()).limit(1))


@pytest.mark.parametrize("mode", ["off", "verified", "full"])
@pytest.mark.parametrize("phrase", [
    "Hi, how are you today?", "Hello, how are you doing today?", "How is it going this morning?",
    "Aaj kaise ho?", "आप आज कैसे हैं?",
])
async def test_ordinary_greeting_preserves_read_context(client, monkeypatch, phrase, mode):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        found = await chat(client, raw, "show desserts under 250", view)
        assert found["kind"] == "options", found
        before = snapshot(uid, view)
        async def forbidden(*args, **kwargs):
            raise AssertionError("Standalone social turn must not infer or call a model")
        with monkeypatch.context() as m:
            m.setattr(agent, "model_intent", forbidden)
            m.setattr(runtime, "propose", forbidden)
            answer = await chat(client, raw, phrase, view)
        assert answer["kind"] == "clarify" and browse.social_response(phrase), answer
        assert answer["text"] == browse.social_response(phrase)
        assert not answer["trace"]
        after = snapshot(uid, view)
        assert durable(after) == durable(before)
        assert after["chat"]["browse_context"] == before["chat"]["browse_context"]
        refined = await chat(client, raw, "What about under 180?", view)
        assert refined["kind"] == "options" and all(
            row["cuisine"] == "Desserts" and row["price"] < 180 for row in refined["options"]
        ), refined


@pytest.mark.parametrize("phrase", [
    "Hi, how are you today? Show desserts under 250",
    "Hello, how are you today? No peanuts",
    "Hi, how are you today? clear the cart",
    "How are you today and add two Gulab Jamun",
    "How are you today? cancel my order",
])
def test_social_does_not_swallow_substantive_request(phrase):
    assert browse.social_response(phrase) is None


@pytest.mark.parametrize("mode", ["off", "verified", "full"])
async def test_today_greeting_revokes_quote_but_preserves_read_offer(client, monkeypatch, mode):
    raw, uid = actor("Delhi", budget=1200)
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "set limit 250", view)
        assert (await chat(client, raw, "add D0505", view))["kind"] == "preview"
        first_quote = latest_quote(uid)
        assert first_quote and first_quote.stage == "first"
        monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
        greeting = await chat(client, raw, "Hi, how are you today?", view)
        assert "please review your cart again" in greeting["text"]
        assert latest_quote(uid).stage == "stale"
        before = snapshot(uid, view)
        assert (await chat(client, raw, "yes", view))["kind"] == "clarify"
        assert durable(snapshot(uid, view)) == durable(before)
        # A read-only offer survives independently, unlike a financial quote.
        monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
        assert (await chat(client, raw, "make it three", view))["kind"] == "blocked"
        before = snapshot(uid, view)
        assert before["chat"]["pending"]["kind"] == "read_offer"
        monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
        greeting = await chat(client, raw, "Hi, how are you today?", view)
        assert greeting["text"] == browse.social_response("Hi, how are you today?")
        assert snapshot(uid, view)["chat"]["pending"] == before["chat"]["pending"]
        answer = await chat(client, raw, "yes do it", view)
        assert answer["kind"] == "options" and all(x["price"] <= 158 for x in answer["options"])
        assert durable(snapshot(uid, view)) == durable(before)


@pytest.mark.parametrize("phrase", ["clear the cart", "clear the cart items", "Clear the cart!", "Please clear the cart items."])
async def test_clear_alias_exact_separate_single_confirmation(client, monkeypatch, phrase):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed_cart(client, raw)
        q = await chat(client, raw, "review cart", view)
        assert q["kind"] == "preview"
        assert latest_quote(uid).stage == "first"
        before = snapshot(uid, view)
        start = await chat(client, raw, phrase, view)
        assert start["kind"] == "clarify" and "reply ‘confirm clear’" in start["text"].lower(), start
        pending = snapshot(uid, view)
        assert durable(pending) == durable(before)
        assert pending["chat"]["clear_request"]["revision"] == before["cart_revision"]
        assert latest_quote(uid).stage == "stale"
        request_id = uuid4().hex
        completed = await chat(client, raw, "confirm clear", view, rid=request_id)
        assert completed["kind"] == "cart" and completed["cart"]["items"] == []
        after = snapshot(uid, view)
        assert after["cart_revision"] == before["cart_revision"] + 1 and after["rules"] == before["rules"]
        assert await chat(client, raw, "confirm clear", view, rid=request_id) == completed
        assert (await chat(client, raw, "confirm clear", view))["kind"] == "clarify"
        assert durable(snapshot(uid, view)) == durable(after)


@pytest.mark.parametrize("phrase", [
    "clear the cart?", "clear the cart items?!", "Please clear the cart?",
    "?clear the cart", "'clear the cart'", "Do not clear the cart",
    "If I say clear the cart", "Can you clear the cart?",
    "Tell me how to clear the cart", "You said clear the cart",
])
async def test_clear_question_echo_negative_conditional_no_capability(client, monkeypatch, phrase):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed_cart(client, raw)
        before = snapshot(uid, view)
        _ = await chat(client, raw, phrase, view)
        after = snapshot(uid, view)
        assert durable(after) == durable(before), (phrase, after)
        assert not after["chat"].get("clear_request"), (phrase, after)
        assert (await chat(client, raw, "confirm clear", view))["kind"] == "clarify"
        assert durable(snapshot(uid, view)) == durable(before)


@pytest.mark.parametrize("answer", ["yes", "yes do it", "haan ji", "no", "confirm clear?", "what if I say confirm clear"])
async def test_clear_generic_or_nonstatement_confirmation_consumes_without_write(client, monkeypatch, answer):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed_cart(client, raw)
        await chat(client, raw, "clear the cart", view)
        before = snapshot(uid, view)
        assert before["chat"].get("clear_request")
        assert (await chat(client, raw, answer, view))["kind"] in ("clarify", "declined")
        after = snapshot(uid, view)
        assert durable(after) == durable(before) and not after["chat"].get("clear_request")
        assert (await chat(client, raw, "confirm clear", view))["kind"] == "clarify"
        assert durable(snapshot(uid, view)) == durable(before)


@pytest.mark.parametrize("mode", ["off", "verified"])
@pytest.mark.parametrize("phrase", ["clear the cart", "clear the cart items", "clear my cart"])
async def test_clear_disabled_in_other_modes(client, monkeypatch, mode, phrase):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed_cart(client, raw)
        before = snapshot(uid, view)
        r = await chat(client, raw, phrase, view)
        assert r["kind"] == "clarify"
        assert not snapshot(uid, view)["chat"].get("clear_request")
        await chat(client, raw, "confirm clear", view)
        assert durable(snapshot(uid, view)) == durable(before)
        monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
        assert (await chat(client, raw, "confirm clear", view))["kind"] == "clarify"
        assert durable(snapshot(uid, view)) == durable(before)


async def test_clear_cannot_cross_revision_view_group_actor_or_rollback(client, monkeypatch):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
    raw, uid = actor()
    guest, guest_uid = actor()
    stranger, _ = actor()
    view, other = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed_cart(client, raw, two=False)
        await chat(client, raw, "clear the cart items", view)
        await rest_add(client, raw, "D0005")
        before = snapshot(uid, view)
        assert (await chat(client, raw, "confirm clear", view))["kind"] == "clarify"
        assert durable(snapshot(uid, view)) == durable(before)
        await chat(client, raw, "clear the cart", view)
        assert (await chat(client, raw, "confirm clear", other))["kind"] == "clarify"
        assert durable(snapshot(uid, view)) == durable(before)
        # A new turn in the requesting view/rollback consumes any outstanding request.
        monkeypatch.setenv("GENIE_CONVERSATION_MODE", "verified")
        assert (await chat(client, raw, "confirm clear", view))["kind"] == "clarify"
        monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
        assert (await chat(client, raw, "confirm clear", view))["kind"] == "clarify"
        assert durable(snapshot(uid, view)) == durable(before)
        assert (await chat(client, guest, "confirm clear", view))["kind"] == "clarify"
        assert durable(snapshot(uid, view)) == durable(before)
        response = await client.post("/api/groups", headers=bearer(raw), json={})
        group = response.json()
        assert response.status_code == 200
        assert (await client.post("/api/groups/join", headers=bearer(guest), json={"invite":group["invite"]})).status_code == 200
        cid=group["cart_id"]
        await rest_add(client, raw, "D0001", cid)
        group_before = snapshot(uid, view, cid)
        for who, ident in ((raw,uid),(guest,guest_uid)):
            assert (await chat(client, who, "clear the cart items", view, cid=cid))["kind"] == "clarify"
            assert not snapshot(ident, view, cid)["chat"].get("clear_request")
            assert (await chat(client, who, "confirm clear", view, cid=cid))["kind"] == "clarify"
            assert durable(snapshot(uid, view, cid)) == durable(group_before)
        status, _ = await say(client, stranger, "clear the cart", view, cid=cid)
        assert status==404
        assert durable(snapshot(uid, view, cid)) == durable(group_before)
        assert durable(snapshot(uid, view)) == durable(before)


async def test_clear_request_expiry_and_reset(client, monkeypatch):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
    raw, uid = actor()
    view=uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed_cart(client, raw)
        await chat(client, raw, "clear the cart", view)
        before = snapshot(uid, view)
        from genie.db import now as original_now
        with monkeypatch.context() as m:
            m.setattr(d, "now", lambda: original_now() + 91)
            assert (await chat(client, raw, "confirm clear", view))["kind"] == "clarify"
        assert durable(snapshot(uid, view)) == durable(before)
        await chat(client, raw, "clear the cart items", view)
        response=await client.post("/api/chat/reset", headers=bearer(raw), json={"view_id":view})
        assert response.status_code==200, response.text
        assert (await chat(client, raw, "confirm clear", view))["kind"] == "clarify"
        assert durable(snapshot(uid, view)) == durable(before)
