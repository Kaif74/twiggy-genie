"""Multilingual memory/privacy and grounded history regression on actual API.

History is seeded locally; these scenarios never submit a checkout or call a
provider. The current actor's stored policy and history epoch stay authoritative.
"""
import socket
from uuid import uuid4

import pytest

from genie import agent
from genie import app as app_mod
from genie import conversation_runtime as runtime
from genie import db as d
from genie.history import history_query, preference_update
from tests.test_api_mcp import web_user
from tests.test_owned_history import ids, prefs, seed
from tests.test_visible_chat_scope import choice, say


def actor(**kwargs):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=1500, **kwargs)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    return raw, uid


def history_fixture(uid):
    for age in (900, 700, 500):
        seed(uid, ["D0169"], age=age)
    seed(uid, ["D0769"], age=200)


def snapshot(uid):
    with d.transaction(False) as db:
        cart = db.get(d.Cart, uid)
        return (
            cart.revision,
            sorted((line.dish, line.quantity) for line in db.scalars(d.select(d.Line).where(d.Line.cart == uid))),
            db.scalar(d.select(d.func.count()).select_from(d.Order).where(d.Order.owner == uid)),
            db.scalar(d.select(d.func.count()).select_from(d.ChatActionReceipt).join(
                d.ChatRequest, d.ChatActionReceipt.request == d.ChatRequest.id,
            ).where(d.ChatRequest.owner == uid)),
        )


@pytest.fixture(autouse=True)
def no_network_or_orders(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("Unexpected network/provider order in synthetic memory regression")

    monkeypatch.setattr(socket, "getaddrinfo", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    original = agent.Turn.tool

    async def guard(self, name, **kwargs):
        assert name not in ("place_order", "cancel_order")
        return await original(self, name, **kwargs)

    monkeypatch.setattr(agent.Turn, "tool", guard)
    monkeypatch.setenv("GENIE_TURN_OBSERVER", "legacy")
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")


@pytest.mark.parametrize("phrase", [
    "Turn off memory", "Please disable memory", "Don't use my order history",
    "Memory band karo", "मेरी मेमोरी बंद करो", "Forget my order history",
    "Turn memory off", "Please stop using my order history",
    "Stop using my purchase history", "I don't want you to use my order history",
    "Can you turn off my memory please?", "Don’t use my previous orders",
    "Please stop using my past orders", "Don't remember my order history",
])
async def test_optout_alias_uses_actor_epoch_and_invalidates_visible_history(client, phrase):
    raw, uid = actor()
    raw2, uid2 = actor()
    history_fixture(uid)
    seed(uid2, ["D0001"])
    with d.transaction() as db:
        db.get(d.User, uid).preferences = {"enabled": True, "cuisine": "Desserts", "spice": "mild"}
        db.get(d.User, uid2).preferences = {"enabled": True, "cuisine": "Chinese"}
    v1, v2, v3 = uuid4().hex, uuid4().hex, uuid4().hex
    rid = uuid4().hex
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, existing = await say(client, raw, "My usual?", v1, rid=rid)
        _, another = await say(client, raw, "My usual?", v2)
        assert ids(existing) == ids(another) == ["D0169", "D0769"]
        old_selection = choice(existing)
        before = snapshot(uid)
        _, off = await say(client, raw, phrase, v2)
        assert off["kind"] == "memory" and "memory is off" in off["text"].lower()
        assert prefs(uid) == {"enabled": False, "cuisine": "Desserts", "spice": "mild", "_history_epoch": 1}
        assert prefs(uid2) == {"enabled": True, "cuisine": "Chinese"}
        assert snapshot(uid)[:3] == before[:3]
        stale, _ = await say(client, raw, "My usual?", v1, rid=rid)
        assert stale == 409
        stale, _ = await say(client, raw, "add D0169", v1, select=old_selection)
        assert stale == 409
        _, ambiguous = await say(client, raw, "add it", v1)
        assert ambiguous["kind"] == "clarify"
        _, no_history = await say(client, raw, "My usual?", v2)
        assert no_history["kind"] == "clarify" and "memory is off" in no_history["text"].lower()
        assert not ids(no_history) and snapshot(uid)[:3] == before[:3]
        _, other = await say(client, raw2, "My usual?", v3)
        assert ids(other) == ["D0001"]
        _, reenable = await say(client, raw, "enable memory", v2)
        assert reenable["kind"] == "memory" and prefs(uid)["_history_epoch"] == 2
        stale, _ = await say(client, raw, "add D0169", v1, select=old_selection)
        assert stale == 409
        assert snapshot(uid)[:3] == before[:3]


@pytest.mark.parametrize("phrase", [
    "How do I turn off memory?",
    "What happens if I disable memory?",
    "My friend said please disable memory",
    "Don't disable memory",
    "I don't want you to turn off memory",
    "Memory band karo and add D0001",
    "How long is my order history stored?",
    "Can you tell me how to turn off my memory?",
    "I don't want you to stop using my order history",
    "Please stop using my wife's order history",
    "Could you turn off my memory if I asked?",
    "Don't show my usual",
    "Please don't show my previous orders to my friend",
    "Don't use my order history just for this search",
])
def test_memory_alias_does_not_treat_mentions_or_compounds_as_optout(phrase):
    before = {"enabled": True, "cuisine": "Chinese", "spice": "spicy"}
    assert preference_update(phrase, before, ("Chinese", "Desserts")) is None


@pytest.mark.parametrize("phrase,expected", [
    ("My usual but Gulab Jamun nahi", ["D0769"]),
    ("My usual but Gulab Jamun नहीं", ["D0769"]),
    ("My usual except Gulab Jamun", ["D0769"]),
    ("Mera usual Dosa Junction 7 se nahi", ["D0769"]),
    ("My usual Dosa Junction 7 से नहीं", ["D0769"]),
    ("My usual, except from Dosa Junction 7", ["D0769"]),
    ("My usual, not Dosa Junction 7", ["D0769"]),
    ("My usual, except Dosa Junction 7", ["D0769"]),
    ("My usual, avoid Dosa Junction 7", ["D0769"]),
    ("Don't show my usual", []),
    ("Mera usual mat dikhana", []),
    ("Don’t tell me my usual", []),
    ("I don’t want to see my usual", []),
    ("Please don’t recommend my favourite", []),
    ("Meri favourite mat recommend karna", []),
    ("मेरा पसंदीदा खाना मत दिखाना", []),
])
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
async def test_rejected_history_never_becomes_a_positive_dish_or_venue(client, monkeypatch, phrase, expected, mode):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    if mode in ("verified", "full"):
        async def no_model(*args, **kwargs):
            raise AssertionError("Owned history must be resolved locally, not sent to an interpreter")
        monkeypatch.setattr(runtime, "propose", no_model)
        monkeypatch.setattr(agent, "model_intent", no_model)
    raw, uid = actor()
    history_fixture(uid)
    before = snapshot(uid)
    v = uuid4().hex
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, previous = await say(client, raw, "My usual?", v)
        assert ids(previous) == ["D0169", "D0769"]
        _, answer = await say(client, raw, phrase, v)
        if expected:
            assert answer["kind"] == "options" and ids(answer) == expected, answer
        else:
            assert answer["kind"] == "clarify" and not ids(answer), answer
            # Old personalized cards are no longer active after refusal.
            _, next_reply = await say(client, raw, "add it", v)
            assert next_reply["kind"] == "clarify", next_reply
        assert snapshot(uid) == before
        assert all(trace["name"] not in ("add_to_cart", "preview_order", "place_order") for trace in answer["trace"])


@pytest.mark.parametrize("text", [
    "My usual, not Dosa Junction 7", "My usual, except Dosa Junction 7",
    "My usual, avoid Dosa Junction 7",
])
def test_bare_venue_exclusions_are_not_positive_history(text):
    query = history_query(text)
    assert query.restaurant_id is None and query.excluded_restaurant == "R007"
    assert query.excluded_dish is None


def test_mixed_venue_roles_preserve_both_sides():
    query = history_query("My usual from Biryani Express 31, not Dosa Junction 7")
    assert query.excluded_restaurant == "R007"
    assert query.restaurant_id != query.excluded_restaurant


def test_venue_suffix_is_not_a_dish_exclusion():
    query = history_query("Mera usual Dosa Junction 7 se nahi")
    assert query.restaurant_id is None and query.excluded_restaurant == "R007"
    assert query.excluded_dish is None


@pytest.mark.parametrize("mode", ["verified", "full"])
@pytest.mark.parametrize("phrase", [
    "Can you turn off my memory please?", "Don’t use my previous orders", "मेरी मेमोरी बंद करो",
])
async def test_optout_alias_current_modes_preserve_epoch_guards(client, monkeypatch, mode, phrase):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    await test_optout_alias_uses_actor_epoch_and_invalidates_visible_history(client, phrase)
