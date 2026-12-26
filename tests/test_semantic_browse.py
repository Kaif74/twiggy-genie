"""Typed read-topic arbitration regressions against local real graph/API.

Only synthetic customers and intercepted provider HTTP completions; no checkout.
"""
from uuid import uuid4

import pytest

from genie import app as app_mod
from genie import chat_replay as replay
from genie import db as d
from tests.conftest import bearer
from tests.test_api_mcp import web_user
from tests.test_contextual_replies import chat, fake_provider  # noqa: F401

WRONG = {
    "mode": "order", "query": "Pani Puri", "cuisine": "Street Food",
    "restaurant": "Urban Junction 109", "quantity": 9, "spend": 9999,
    "diet": "nonveg", "minutes": 90, "allergens": [],
}


def frame(raw):
    with d.transaction(False) as db:
        user = d.identify(db, raw)
        row = db.get(d.Chat, replay.scope_key(user.id, user.id, None))
        return row.state.get("browse_context", {}) if row else {}


async def say(client, raw, prompt):
    return await chat(client, raw, prompt, uuid4().hex)


async def unchanged(client, raw, before=None):
    cart = (await client.get("/api/cart", headers=bearer(raw))).json()
    assert not cart["items"]
    assert cart["total"] == 0
    assert (await client.get("/api/orders", headers=bearer(raw))).json() == []
    if before is not None:
        assert cart["revision"] == before


def assert_read(answer):
    assert not {x["name"] for x in answer["trace"]} & {
        "add_to_cart", "edit_cart", "preview_order", "place_order",
    }


def assert_options(answer, cap, *, query=None, category=None, eta=None):
    assert answer["kind"] == "options", answer
    assert answer["options"]
    for row in answer["options"]:
        assert row["price"] <= cap
        if query:
            assert query.casefold() in row["name"].casefold()
        if category:
            assert row["cuisine"] == category
        if eta is not None:
            assert row["eta_minutes"] <= eta
        assert row["veg_type"] == "veg"
        assert "peanut" not in row["allergens"]
    assert_read(answer)


@pytest.mark.parametrize("mode", ["offline", "correct", "wrong", "503", "invalid", "empty"])
@pytest.mark.asyncio
async def test_biryani_to_drinks_to_explicit_general_availability(client, fake_provider, monkeypatch, mode):  # noqa: F811
    calls, model, settings = fake_provider
    raw, _ = web_user(city="Delhi", diet="veg", allergens=["peanut"], budget=500)
    if mode == "offline":
        monkeypatch.delenv("DEEPSEEK_API_KEY")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        for prompt, query, expected, cap in [
            ("biryani under 100 hai kya?", "biryani", "no_match", 99),
            ("under 100 kuch peene ko hai kya?", "beverage", "no_match", 99),
            ("under 100 kya available hai?", "", "general", 99),
            ("under 200 rupees available option", "", "general", 199),
        ]:
            model.clear()
            model.update({"query": query, "mode": "search", "spend": cap} if mode == "correct" else
                         WRONG if mode == "wrong" else {"quantity": 1000} if mode == "invalid" else {})
            if mode == "503":
                settings["intent_failure"] = True
            response = await say(client, raw, prompt)
            current = frame(raw)
            assert current["query"].casefold() == query
            assert current["cuisine"] == ""
            assert current["spend"] == cap
            if expected == "no_match":
                assert response["kind"] == "no_match", response
                assert not response.get("options")
            elif response["kind"] == "options":
                assert_options(response, cap)
            else:
                assert response["kind"] == "no_match", response
                # Honest no-match, never stale-topic carryover. At ₹199,
                # fixture has eligible options in Delhi.
                assert cap == 99
            assert_read(response)
            await unchanged(client, raw, 0)
    assert bool(calls) == (mode != "offline")


@pytest.mark.parametrize("prompt,query", [
    ("Show me drinks under 200", "beverage"),
    ("Tea under ₹250?", "tea"),
    ("Kuch coffee dikhao", "coffee"),
    ("Juice ke options batao", "juice"),
    ("Show hot soup with noodles under ₹400", "soup"),
    ("Show me cakes under ₹500", "cake"),
    ("कुछ पीने को है क्या", "beverage"),
])
@pytest.mark.parametrize("mode", ["offline", "correct", "wrong"])
@pytest.mark.asyncio
async def test_unsupported_topics_are_truthful_not_unrelated_food(client, fake_provider, monkeypatch, prompt, query, mode):  # noqa: F811
    _, model, _ = fake_provider
    model.clear()
    model.update({"query": query, "mode": "search"} if mode == "correct" else WRONG)
    if mode == "offline":
        monkeypatch.delenv("DEEPSEEK_API_KEY")
    raw, _ = web_user(city="Bengaluru", diet="veg", allergens=["peanut"], budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        response = await say(client, raw, prompt)
        assert response["kind"] == "no_match", response
        assert not response.get("options")
        assert frame(raw)["query"] == query
        refined = await say(client, raw, "What about under ₹500?")
        assert refined["kind"] == "no_match", refined
        assert frame(raw)["query"] == query
        await unchanged(client, raw, 0)


@pytest.mark.parametrize("prompt,query,cuisine", [
    ("Show me something for a sugar rush under ₹250", "", "Desserts"),
    ("Kuch sugary treat dikhao under ₹250, bas options", "", "Desserts"),
    ("Show steamed rice cakes with lentil soup under ₹400", "Idli Sambar", ""),
    ("Show Indian cottage cheese in tomato sauce under ₹400", "Paneer Butter Masala", ""),
    ("Kuch chatpata under ₹250 dikhao", "", "Street Food"),
    ("Chawal wala kuch dikhao under ₹400", "rice", ""),
])
@pytest.mark.parametrize("mode", ["offline", "correct", "wrong"])
@pytest.mark.asyncio
async def test_grounded_semantic_reads(client, fake_provider, monkeypatch, prompt, query, cuisine, mode):  # noqa: F811
    _, model, _ = fake_provider
    model.clear()
    model.update({"query": query, "cuisine": cuisine, "mode": "search"} if mode == "correct" else WRONG)
    if mode == "offline":
        monkeypatch.delenv("DEEPSEEK_API_KEY")
    raw, _ = web_user(city="Bengaluru", diet="veg", allergens=["peanut"], budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result = await say(client, raw, prompt)
        assert_options(result, 399 if "400" in prompt else 249, query=query, category=cuisine)
        assert frame(raw)["query"] == query
        assert frame(raw)["cuisine"] == cuisine
        await unchanged(client, raw, 0)


@pytest.mark.parametrize("mode", ["offline", "correct", "wrong"])
@pytest.mark.asyncio
async def test_explicit_topic_changes_and_filter_only_refinement(client, fake_provider, monkeypatch, mode):  # noqa: F811
    _, model, _ = fake_provider
    model.clear()
    model.update({"query": "beverage", "mode": "search"} if mode == "correct" else WRONG)
    if mode == "offline":
        monkeypatch.delenv("DEEPSEEK_API_KEY")
    raw, _ = web_user(city="Bengaluru", diet="veg", allergens=["peanut"], budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert_options(await say(client, raw, "Show desserts under ₹250"), 249, category="Desserts")
        assert_options(await say(client, raw, "What about under ₹160?"), 159, category="Desserts")
        drink = await say(client, raw, "No, not dessert. I mean something to drink under ₹200")
        assert drink["kind"] == "no_match", drink
        assert frame(raw)["query"] == "beverage"
        assert frame(raw)["cuisine"] == ""
        assert_options(await say(client, raw, "Show savory snacks instead, not sweet, under ₹250"), 249, category="Street Food")
        assert_options(await say(client, raw, "Actually show steamed rice cakes with lentil soup under ₹400"), 399, query="Idli Sambar")
        await unchanged(client, raw, 0)


@pytest.mark.parametrize("mode", ["offline", "correct", "wrong", "503", "invalid", "empty"])
@pytest.mark.asyncio
async def test_model_only_description_is_grounded_and_read_only(client, fake_provider, monkeypatch, mode):  # noqa: F811
    calls, model, settings = fake_provider
    raw, _ = web_user(city="Bengaluru", diet="veg", allergens=["peanut"], budget=500)
    if mode == "offline":
        monkeypatch.delenv("DEEPSEEK_API_KEY")
    model.clear()
    model.update({"query": "Jeera Rice", "mode": "search", "quantity": 9, "spend": 9999,
                  "diet": "nonveg", "allergens": []} if mode == "correct" else
                 WRONG if mode == "wrong" else {"quantity": 1000} if mode == "invalid" else {})
    if mode == "503":
        settings["intent_failure"] = True
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await say(client, raw, "Set limit 399")
        await say(client, raw, "Show desserts under ₹250")
        response = await say(client, raw, "Actually show cumin seasoned rice under ₹500")
        if mode == "correct":
            assert_options(response, 399, query="Jeera Rice")
            assert frame(raw)["query"] == "Jeera Rice"
            assert frame(raw)["quantity"] == 1
            assert frame(raw)["spend"] == 499
        else:
            assert response["kind"] == "clarify", response
            assert not response.get("options")
            assert frame(raw)["topic_status"] == "unresolved"
            # Price alone must not silently bring back the rejected dessert task.
            followup = await say(client, raw, "What about under ₹200?")
            assert followup["kind"] == "clarify", followup
        with d.transaction(False) as db:
            user = d.identify(db, raw)
            cart = db.get(d.Cart, user.id)
            assert cart.rules["max_total"] == 399
            assert user.profile["budget"] == 500
        await unchanged(client, raw)
    assert bool(calls) == (mode != "offline")


@pytest.mark.parametrize("prompt", [
    "Show me moon rocks under ₹250",
    "Show me frobnitz from Dosa Junction 7 under ₹250",
    "Show me dessert, but not sweet or desserts under ₹250",
])
@pytest.mark.asyncio
async def test_model_guess_cannot_resolve_unknown_or_rejected_subject(client, fake_provider, prompt):  # noqa: F811
    _, model, _ = fake_provider
    model.clear()
    model.update({"query": "Pani Puri", "cuisine": "Street Food", "mode": "search"})
    raw, _ = web_user(city="Bengaluru", diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        before = await say(client, raw, "Show desserts under ₹250")
        assert_options(before, 249, category="Desserts")
        response = await say(client, raw, prompt)
        assert response["kind"] == "clarify", response
        assert not response.get("options")
        assert_read(response)
        await unchanged(client, raw, 0)


@pytest.mark.asyncio
async def test_unavailable_read_offer_yes_cannot_broaden_or_mutate(client):
    raw, _ = web_user(city="Bengaluru", diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result = await say(client, raw, "Tea under ₹250?")
        assert result["kind"] == "no_match", result
        resumed = await say(client, raw, "yes")
        assert resumed["kind"] == "no_match", resumed
        assert not resumed.get("options")
        assert frame(raw)["query"] == "tea"
        await unchanged(client, raw, 0)


@pytest.mark.parametrize("prompt", [
    "What's available under ₹200?",
    "Available food options under ₹200",
    "List all food options under ₹200",
    "Sab options under 200 dikhao",
    "₹200 के अंदर कुछ भी मिल रहा है क्या",
    "Do you have anything under ₹200, not biryani?",
])
@pytest.mark.asyncio
async def test_explicit_generic_paraphrases_reset_topic(client, prompt):
    raw, _ = web_user(city="Delhi", diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        no_match = await say(client, raw, "biryani under 100 hai kya?")
        assert no_match["kind"] == "no_match"
        response = await say(client, raw, prompt)
        assert response["kind"] == "options", response
        assert_options(response, 199)
        assert not frame(raw)["query"] and not frame(raw)["cuisine"]
        if "not biryani" in prompt or "No biryani" in prompt:
            assert all("biryani" not in x["name"].casefold() for x in response["options"])
        await unchanged(client, raw, 0)


@pytest.mark.asyncio
async def test_genuine_dietary_broad_read_is_not_unknown_topic(client):
    raw, _ = web_user(city="Delhi", diet="jain", allergens=["gluten"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        response = await say(client, raw, "jain food, gluten free")
        assert response["kind"] == "options", response
        assert all(x["jain_friendly"] and "gluten" not in x["allergens"] for x in response["options"])
        await unchanged(client, raw)


@pytest.mark.parametrize("phrase,exclude", [
    ("No biryani, any other food under ₹200?", "biryani"),
    ("You said no biryani under 100. What other food under 200?", None),
])
def test_explicit_dish_rejection_or_prior_result_echo_resolves_new_read_topic(phrase, exclude):
    # The separate food declaration gate operates before this resolver.
    # Its known false "biryani" ingredient hold is fixed in Track1; the
    # composed graph must exercise these exact prompts after that fix.
    from genie.browse import resolve_browse
    prior = resolve_browse(None, "biryani under 100 hai kya?").task
    result = resolve_browse(prior, phrase)
    assert result.kind == "new"
    assert result.task.query == result.task.cuisine == ""
    assert result.task.spend == 199
    assert result.task.excluded_dish == exclude


@pytest.mark.parametrize("mode", ["offline", "correct", "wrong"])
@pytest.mark.asyncio
async def test_explicit_other_food_after_rejecting_prior_dish_applies_new_cap(client, fake_provider, monkeypatch, mode):  # noqa: F811
    _, model, _ = fake_provider
    model.clear()
    model.update({"mode": "search"} if mode == "correct" else WRONG)
    if mode == "offline":
        monkeypatch.delenv("DEEPSEEK_API_KEY")
    raw, _ = web_user(city="Mumbai", diet="veg", allergens=["peanut"], budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert_options(await say(client, raw, "Show biryani under 500"), 499, query="biryani")
        options = await say(client, raw, "I don't want biryani. Show any other food under ₹200")
        assert_options(options, 199)
        assert all("biryani" not in x["name"].casefold() for x in options["options"])
        task = frame(raw)
        assert not task["query"] and not task["cuisine"]
        assert task["spend"] == 199 and task["excluded_dish"].casefold() == "biryani"
        refined = await say(client, raw, "Within 45 minutes")
        if refined["kind"] == "options":
            assert_options(refined, 199, eta=45)
            assert all("biryani" not in x["name"].casefold() for x in refined["options"])
        else:
            assert refined["kind"] == "no_match"
        assert frame(raw)["spend"] == 199 and frame(raw)["minutes"] == 45
        await unchanged(client, raw, 0)


@pytest.mark.parametrize("mode", ["offline", "wrong"])
@pytest.mark.asyncio
async def test_bare_anything_price_refines_current_topic(client, fake_provider, monkeypatch, mode):  # noqa: F811
    _, model, _ = fake_provider
    model.clear()
    model.update(WRONG)
    if mode == "offline":
        monkeypatch.delenv("DEEPSEEK_API_KEY")
    raw, _ = web_user(city="Bengaluru", diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert_options(await say(client, raw, "Show desserts under ₹250"), 249, category="Desserts")
        result = await say(client, raw, "Is there anything under ₹160?")
        assert_options(result, 159, category="Desserts")
        assert frame(raw)["cuisine"] == "Desserts"
        await unchanged(client, raw, 0)


@pytest.mark.asyncio
async def test_rejected_only_topic_applies_filters_before_clarification(client):
    raw, _ = web_user(city="Mumbai", diet="veg", allergens=["peanut"], budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert_options(await say(client, raw, "Show biryani under 500"), 499, query="biryani")
        rejected = await say(client, raw, "I don't want biryani under ₹200")
        assert rejected["kind"] == "clarify", rejected
        task = frame(raw)
        assert task["spend"] == 199 and task["excluded_dish"].casefold() == "biryani"
        assert task["topic_status"] == "unresolved"
        assert not task["query"]
        result = await say(client, raw, "Within 45 minutes")
        assert result["kind"] == "clarify", result
        assert frame(raw)["spend"] == 199 and frame(raw)["minutes"] == 45
        await unchanged(client, raw, 0)


def test_english_do_auxiliary_phrase_retains_read_topic_and_cap():
    # Track3 owns number-role classification: base parser interprets the
    # English auxiliary "Do" as Hindi two. This checks only the read-topic
    # fix; combined real-graph regression must establish quantity one and
    # eligible dessert results after the separate number-role repair.
    from genie.browse import resolve_browse
    prior = resolve_browse(None, "Show desserts under ₹250").task
    response = resolve_browse(prior, "Do you have anything under ₹160?")
    assert response.kind == "refinement"
    assert response.task.cuisine == "Desserts" and response.task.spend == 159


@pytest.mark.parametrize("greeting", ["hi", "hello", "hey Genie"])
@pytest.mark.asyncio
async def test_whole_greeting_does_not_create_unknown_browse_subject(client, greeting):
    raw, _ = web_user(city="Bengaluru", diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        reply = await say(client, raw, greeting)
        assert reply["kind"] == "clarify", reply
        assert not frame(raw)
        general = await say(client, raw, "under ₹200")
        assert_options(general, 199)
        assert not frame(raw)["query"] and not frame(raw)["cuisine"]
        await unchanged(client, raw, 0)


@pytest.mark.parametrize("greeting", ["hi", "hello", "hey Genie"])
@pytest.mark.asyncio
async def test_whole_greeting_preserves_prior_topic_for_next_price(client, greeting):
    raw, _ = web_user(city="Bengaluru", diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert_options(await say(client, raw, "Show desserts under ₹250"), 249, category="Desserts")
        reply = await say(client, raw, greeting)
        assert reply["kind"] == "clarify", reply
        assert frame(raw)["cuisine"] == "Desserts" and frame(raw)["spend"] == 249
        assert_options(await say(client, raw, "under ₹160"), 159, category="Desserts")
        await unchanged(client, raw, 0)


@pytest.mark.asyncio
async def test_greeting_prefix_does_not_hide_actual_subject(client):
    raw, _ = web_user(city="Bengaluru", diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert_options(await say(client, raw, "Hi, kuch meetha hai kya 180 ke under"), 179, category="Desserts")
        await unchanged(client, raw, 0)
