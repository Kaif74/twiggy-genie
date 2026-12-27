"""Standalone social turns are local and never authorize a commerce action."""
from uuid import uuid4

import pytest

from genie import agent
from genie import app as app_mod
from genie import conversation_runtime as runtime
from genie.browse import social_response
from tests.test_smoke_memory_fixes import actor, no_network_or_orders, snapshot  # noqa: F401
from tests.test_visible_chat_scope import say


@pytest.mark.parametrize("mode", ["off", "verified", "full"])
@pytest.mark.parametrize("phrase", [
    "Hi, how are you?", "Hello, how is it going?", "hi kaise ho?",
    "kaise ho genie?", "आप कैसे हैं?", "good morning", "namaskar",
    "शुभ प्रभात", "Bohot badhiya shukriya",
])
async def test_social_is_natural_and_retains_read_task(client, monkeypatch, mode, phrase):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    raw, uid = actor()
    v = uuid4().hex
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, shown = await say(client, raw, "show desserts under 250", v)
        assert shown["kind"] == "options", shown
        before = snapshot(uid)
        async def forbidden(*args, **kwargs):
            raise AssertionError("Standalone social intent should not call model")
        with monkeypatch.context() as m:
            m.setattr(agent, "model_intent", forbidden)
            m.setattr(runtime, "propose", forbidden)
            _, answer = await say(client, raw, phrase, v)
        assert answer["kind"] == "clarify" and answer["text"] == social_response(phrase)
        assert not answer["trace"] and snapshot(uid) == before
        _, later = await say(client, raw, "What about under 180?", v)
        assert later["kind"] == "options", later
        assert later["options"] and all(x["price"] < 180 and x["cuisine"] == "Desserts" for x in later["options"])
        assert snapshot(uid) == before


@pytest.mark.parametrize("phrase", [
    "Hi, anything sweet?", "Hi, add two dosa", "Hello, don't add rice",
    "Good morning, clear my cart", "Thanks, under ₹180", "Hi, I am allergic to peanuts",
    "Hi how are you and add D0169", "Thanks but no dairy",
    "Hello, what is my order status?", "Good morning, turn memory off",
])
def test_social_classifier_does_not_swallow_substantive_clauses(phrase):
    assert social_response(phrase) is None


@pytest.mark.parametrize("mode", ["off", "verified", "full"])
async def test_social_never_carries_checkout_confirmation(client, monkeypatch, mode):
    raw, uid = actor()
    v = uuid4().hex
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, added = await say(client, raw, "add D0169", v)
        assert added["kind"] == "preview", added
        before = snapshot(uid)
        monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
        _, social = await say(client, raw, "Hi, how are you?", v)
        assert "please review your cart again" in social["text"]
        _, after = await say(client, raw, "yes", v)
        assert after["kind"] == "clarify"
        assert snapshot(uid)[:3] == before[:3]


@pytest.mark.parametrize("mode", ["off", "verified", "full"])
async def test_greeting_does_not_destroy_read_only_offer(client, monkeypatch, mode):
    from genie import db as d
    from tests.test_api_mcp import web_user
    raw, _ = web_user(city="Delhi", diet="veg", budget=1200)
    v = uuid4().hex
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await say(client, raw, "set limit 250", v)
        _, added = await say(client, raw, "add D0505", v)
        assert added["kind"] == "preview"
        _, blocked = await say(client, raw, "make it three", v)
        assert blocked["kind"] == "blocked"
        before = snapshot(uid)
        monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
        _, social = await say(client, raw, "hi how are you?", v)
        assert social["text"] == social_response("hi how are you?")
        _, answer = await say(client, raw, "yes do it", v)
        assert answer["kind"] == "options", answer
        assert all(x["price"] <= 158 for x in answer["options"])
        assert snapshot(uid) == before
