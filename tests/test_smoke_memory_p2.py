"""Actual API regression for multilingual personal history and scoped questions."""
from uuid import uuid4

import pytest

from genie import agent
from genie import app as app_mod
from genie import conversation_runtime as runtime
from genie import db as d
from genie.history import preference_update
from tests.test_owned_history import ids, prefs
from tests.test_smoke_memory_fixes import (
    actor,
    history_fixture,
    no_network_or_orders,  # noqa: F401
    snapshot,
)
from tests.test_visible_chat_scope import say


@pytest.mark.parametrize("phrase,expected", [
    ("Show me my favourites", ["D0169"]),
    ("What do I order most often?", ["D0169"]),
    ("What's my go-to order?", ["D0169", "D0769"]),
    ("Jo main aksar order karta hoon woh dikhao", ["D0169"]),
    ("मैं अक्सर क्या मंगाता हूँ?", ["D0169"]),
    ("मेरा पसंदीदा खाना दिखाओ", ["D0169"]),
    ("Meri favorite dish kya hai?", ["D0169"]),
    ("मेरा पिछला ऑर्डर क्या था?", ["D0769"]),
    ("Pichli baar jo mangaya tha wo dikhao", ["D0769"]),
    ("Show what I've ordered most often", ["D0169"]),
    ("Kuch naya jo maine pehle order nahi kiya", None),
])
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
async def test_multilingual_owned_history_routes_locally(client, monkeypatch, phrase, expected, mode):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)

    async def forbidden(*args, **kwargs):
        raise AssertionError("History must not call the provider")

    monkeypatch.setattr(agent, "model_intent", forbidden)
    monkeypatch.setattr(runtime, "propose", forbidden)
    raw, uid = actor()
    history_fixture(uid)
    before = snapshot(uid)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, answer = await say(client, raw, phrase, uuid4().hex)
        assert answer["kind"] == "options", answer
        if expected is not None:
            assert ids(answer) == expected, answer
        else:
            assert ids(answer) and not set(ids(answer)) & {"D0169", "D0769"}
        assert snapshot(uid) == before
        assert all(t["name"] not in ("add_to_cart", "preview_order", "place_order") for t in answer["trace"])


@pytest.mark.parametrize("phrase", [
    "Mera favourite kya hai?", "मेरा पसंदीदा खाना क्या है?",
])
async def test_no_history_discloses_absence_not_generic_food(client, phrase):
    raw, uid = actor()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, r = await say(client, raw, phrase, uuid4().hex)
        assert r["kind"] == "clarify" and "personal delivered favourite" in r["text"]
        assert snapshot(uid) == (0, [], 0, 0)


@pytest.mark.parametrize("phrase,expected", [
    ("Yaad rakhna mujhe Chinese pasand hai", {"enabled": True, "cuisine": "Chinese", "spice": "spicy"}),
    ("Remember mujhe spicy food pasand nahi", {"enabled": True, "cuisine": "Desserts", "spice": "mild"}),
    ("Meri spicy preference bhool jao", {"enabled": True, "cuisine": "Desserts"}),
])
async def test_preference_edit_scoped_and_multilingual(client, phrase, expected):
    raw, uid = actor()
    with d.transaction() as db:
        db.get(d.User, uid).preferences = {"enabled": True, "cuisine": "Desserts", "spice": "spicy"}
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, answer = await say(client, raw, phrase, uuid4().hex)
        assert answer["kind"] == "memory"
        assert prefs(uid) == {**expected, "_history_epoch": 1}
        assert snapshot(uid)[:3] == (0, [], 0)


@pytest.mark.parametrize("phrase", [
    "Mujhe Chinese pasand hai", "My friend likes Chinese",
    "Yaad rakhna mujhe Chinese pasand nahi",
    "Yaad rakhna mujhe Chinese pasand hai and order it",
    "Yaad rakhna mujhe Chinese and spicy pasand hai",
])
def test_casual_or_ambiguous_multilingual_preference_never_mutates(phrase):
    previous = {"enabled": True, "cuisine": "Desserts"}
    assert preference_update(phrase, previous, ("Chinese", "Desserts")) is None


@pytest.mark.parametrize("prompt", [
    "same restaurant se aur kya available?",
    "usi restaurant se aur kya hai",
    "What else is available at the same restaurant?",
    "उसी रेस्टोरेंट में और क्या है?",
])
@pytest.mark.parametrize("mode", ["off", "full"])
async def test_same_restaurant_general_followup_retains_venue_and_price(client, monkeypatch, prompt, mode):
    from genie.intent import Intent
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)

    async def wrong_model(*args, **kwargs):
        return Intent(mode="order", query="dosa", restaurant="Imaginary Restaurant", quantity=9)

    # Exact contextual venue and prior price may not be widened by an
    # adversarial synthetic fallback model in full mode.
    monkeypatch.setattr(agent, "model_intent", wrong_model)
    raw, uid = actor()
    history_fixture(uid)
    v = uuid4().hex
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, first = await say(client, raw, "My usual from Dosa Junction 7 under 200", v)
        assert ids(first) == ["D0169"]
        before = snapshot(uid)
        _, followup = await say(client, raw, prompt, v)
        assert followup["kind"] == "options", followup
        assert all(x["restaurant"] == "Dosa Junction 7" and x["price"] < 200 for x in followup["options"])
        with d.transaction(False) as db:
            chat = db.scalar(d.select(d.Chat).where(d.Chat.owner == uid))
            frame = chat.state["browse_context"]
        assert frame["restaurant_id"] == "R007" and frame["history_mode"] is None
        assert frame["spend"] == 199 and snapshot(uid) == before


async def test_same_restaurant_without_prior_venue_never_guesses(client):
    raw, uid = actor()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, answer = await say(client, raw, "same restaurant se aur kya available?", uuid4().hex)
        assert answer["kind"] == "clarify" and "restaurant" in answer["text"]
        assert snapshot(uid) == (0, [], 0, 0)


@pytest.mark.parametrize("answer", ["haan ji", "हाँ जी", "nahi chahiye", "नहीं चाहिए"])
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
async def test_read_offer_accept_or_decline_without_financial_authority(client, monkeypatch, answer, mode):
    # A ₹250 cap and ₹92 Vada Pav leave ₹158; an extra two units are
    # refused and a separate read-only offer is issued.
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
        # The pending read offer is already server-issued. Test each
        # routing mode on exactly the same valid persisted capability.
        monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
        _, response = await say(client, raw, answer, v)
        if answer in ("haan ji", "हाँ जी"):
            assert response["kind"] == "options" and response["options"]
            assert all(x["price"] <= 158 and x["restaurant"] == "Dosa Cafe 21" for x in response["options"])
        else:
            assert response["kind"] == "declined"
        assert snapshot(uid) == before
        # A fresh exact review may grant checkout authority, but a polite
        # read-only affirmative does not approve it.
        _, preview = await say(client, raw, "review cart", v)
        assert preview["kind"] == "preview"
        _, denied = await say(client, raw, "haan ji", v)
        assert denied["kind"] == "clarify" and "haven't authorized" in denied["text"]
        assert snapshot(uid)[:3] == before[:3]

@pytest.mark.parametrize("phrase", [
    "Meri favorite dish mat dikhao", "Mera pichla order mat dikhana",
    "I don't want you to show my usual", "Can you not show my usual?",
    "Please avoid showing my favourite", "Mera favorite dish dikhana mat",
    "मेरा पिछला ऑर्डर दिखाना मत", "My usual, please don't show it",
    "Mera go-to order nahi dikhana", "Mera regular meal mat batao",
    "Pichli baar jo mangaya tha wo mat dikhao",
    "Jo main aksar order karta hoon woh mat dikhao",
    "Don't tell me what I have ordered most often",
    "मेरा पसंदीदा खाना मत दिखाओ", "मेरा पिछला ऑर्डर मत दिखाना",
    "मैं अक्सर क्या मंगाता हूँ मत बताओ",
])
@pytest.mark.parametrize("mode", ["off", "full"])
async def test_new_history_aliases_respect_explicit_display_refusal(client, monkeypatch, phrase, mode):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    async def forbidden(*args, **kwargs):
        raise AssertionError("A history display refusal must be resolved locally")
    monkeypatch.setattr(agent, "model_intent", forbidden)
    monkeypatch.setattr(runtime, "propose", forbidden)
    raw, uid = actor()
    history_fixture(uid)
    v = uuid4().hex
    async with app_mod.app.router.lifespan_context(app_mod.app):
        before = snapshot(uid)
        prior_prefs = prefs(uid)
        _, offered = await say(client, raw, "My usual?", v)
        assert ids(offered) == ["D0169", "D0769"]
        _, denied = await say(client, raw, phrase, v)
        assert denied["kind"] == "clarify" and not ids(denied), denied
        assert snapshot(uid) == before and prefs(uid) == prior_prefs
        _, allowed = await say(client, raw, "My usual?", v)
        assert ids(allowed) == ["D0169", "D0769"]

@pytest.mark.parametrize("phrase", [
    "My usual but don't show the Gulab Jamun",
    "My usual but don't recommend Gulab Jamun",
    "My usual but don't want to see Gulab Jamun",
])
async def test_declining_named_history_dish_preserves_other_history(client, phrase):
    raw, uid = actor()
    history_fixture(uid)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        before = snapshot(uid)
        _, answer = await say(client, raw, phrase, uuid4().hex)
        assert answer["kind"] == "options" and ids(answer) == ["D0769"], answer
        assert snapshot(uid) == before

@pytest.mark.parametrize("phrase,known,unknown", [
    ("Please avoid showing my favourite", set(), set()),
    ("Avoid displaying my usual order", set(), set()),
    ("Avoid recommending my previous orders", set(), set()),
    ("Please avoid showing my favourite, no peanuts", {"peanut"}, set()),
    ("Please avoid showing my favourite and no peanuts", {"peanut"}, set()),
    ("Avoid showing my favourite, I am allergic to sesame", set(), {"sesame"}),
    ("Please avoid peanuts", {"peanut"}, set()),
    ("I am allergic to caffeine", set(), {"caffeine"}),
])
def test_history_display_negation_never_becomes_frivolous_food_hold(phrase, known, unknown):
    from genie.intent import food_declaration
    declaration = food_declaration(phrase)
    assert declaration.allergens == known and declaration.unknown == unknown


@pytest.mark.parametrize("mode", ["off", "full"])
async def test_history_decline_with_real_food_restriction_persists_only_food_policy(client, monkeypatch, mode):
    from tests.test_food_declarations import rules
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    raw, uid = actor()
    history_fixture(uid)
    v = uuid4().hex
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, offered = await say(client, raw, "My usual?", v)
        assert ids(offered) == ["D0169", "D0769"]
        before = snapshot(uid)
        _, denied = await say(client, raw, "Please avoid showing my favourite, no peanuts", v)
        assert denied["kind"] == "clarify" and not ids(denied), denied
        after = snapshot(uid)
        assert after[0] == before[0] + 1 and after[1:3] == before[1:3]
        assert rules(raw).get("allergens") == ["peanut"]
        assert not rules(raw).get("unverified_food_names")
