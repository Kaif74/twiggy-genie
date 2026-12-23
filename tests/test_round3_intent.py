"""Reproduce live UAT outcomes using the real graph, MCP and SQLite.

Provider arguments are synthetic boundary fixtures; live UAT did not expose
raw arguments. No provider requests are made.
"""

import pytest

from genie import agent
from genie import app as app_mod
from genie.intent import Intent
from tests.test_agent import new_eval, order_count, quantities, turn


@pytest.mark.parametrize(
    ("phrase", "model"),
    [
        ("Kuchh Meetha Hai Kya", {"query": "meetha", "mode": "search", "language": "hi"}),
        ("Kuch meetha ho jaye", {"query": "sweet", "mode": "search", "language": "hi"}),
        ("कुछ मीठा है क्या?", {"query": "मीठा", "mode": "order", "language": "hi"}),
        ("no I am looking for something sweet", {"query": "sweet", "mode": "search"}),
        ("is there sweet", {"query": "sweet", "mode": "search"}),
        ("Show me desserts under ₹300, please", {"query": "dessert", "mode": "search"}),
    ],
)
@pytest.mark.asyncio
async def test_dessert_requests_are_relevant_read_only(phrase, model, monkeypatch):
    async def fake_model(text, usage, *, user_id):
        assert text == phrase
        usage.update(live=True, served_model="deepseek-flash")
        return Intent(**model)

    monkeypatch.setattr(agent, "model_intent", fake_model)
    raw, uid = new_eval(diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await turn(raw, uid, phrase, live=True)
        assert found["usage"]["live"] is True
        assert found["kind"] == "options", found
        assert found["options"]
        assert all(dish["cuisine"] == "Desserts" for dish in found["options"])
        assert all(dish["veg_type"] == "veg" and "peanut" not in dish["allergens"] for dish in found["options"])
        if "300" in phrase:
            assert all(dish["price"] < 300 for dish in found["options"])
        assert quantities(raw) == (0, {})
        assert order_count(uid) == 0
        assert not any(x["name"] in ("add_to_cart", "preview_order", "place_order") for x in found["trace"])


@pytest.mark.asyncio
async def test_negated_add_never_mutates_or_preserves_pending_approval(monkeypatch):
    phrase = "Don't add a dosa, just show me the options"

    async def fake_model(text, usage, *, user_id):
        usage.update(live=True, served_model="deepseek-flash")
        return Intent(query="dosa", mode="search")

    monkeypatch.setattr(agent, "model_intent", fake_model)
    raw, uid = new_eval(diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await turn(raw, uid, phrase, live=True)
        assert found["usage"]["live"] is True
        assert found["kind"] == "options", found
        assert quantities(raw) == (0, {})
        assert not any(x["name"] in ("add_to_cart", "preview_order", "place_order") for x in found["trace"])
        await turn(raw, uid, "add D0001")
        baseline = quantities(raw)
        found = await turn(raw, uid, phrase, live=True)
        assert quantities(raw) == baseline
        assert found["kind"] == "options"
        assert (await turn(raw, uid, "yes"))["kind"] == "clarify"
        assert order_count(uid) == 0


@pytest.mark.parametrize(
    "phrase",
    [
        "Kuchh Meetha Hai Kya",
        "Kuch meetha ho jaye",
        "कुछ मीठा है क्या?",
        "no I am looking for something sweet",
        "is there sweet",
        "Show me desserts under ₹300, please",
    ],
)
@pytest.mark.asyncio
async def test_dessert_category_also_works_without_inference(phrase):
    raw, uid = new_eval(diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await turn(raw, uid, phrase)
        assert found["usage"] == {}
        assert found["kind"] == "options"
        assert all(x["cuisine"] == "Desserts" for x in found["options"])
        assert all("peanut" not in x["allergens"] for x in found["options"])
        assert quantities(raw) == (0, {})
        assert order_count(uid) == 0


@pytest.mark.parametrize(
    "phrase",
    [
        "Could you recommend a dosa?",
        "I want to see dosa options",
        "Please show me dosa",
        "Don't add a dosa, just show me the options",
        "What can I order?",
        "Show me dosa for two",
        "I want to know if there is something sweet",
        "I want to check how much a dosa costs",
        "Kuch meetha chahiye",
        "Order dosa mat karo",
        "for two",
        "chahiye",
        "I want something sweet",
        "I want a dosa, no add",
        "order dosa but don't automatically add it",
        "I want a dosa, no need to add",
        "order dosa without adding it",
    ],
)
@pytest.mark.asyncio
async def test_model_only_mutation_does_not_authorize_a_cart_write(phrase, monkeypatch):
    async def fake_model(text, usage, *, user_id):
        usage.update(live=True)
        return Intent(query="dosa", mode="order")

    monkeypatch.setattr(agent, "model_intent", fake_model)
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await turn(raw, uid, phrase, live=True)
        assert quantities(raw) == (0, {})
        assert order_count(uid) == 0
        assert found["kind"] in ("options", "clarify")
        if phrase == "order dosa without adding it":
            assert found["kind"] == "options"
            assert found["usage"]["live"] is True
            # The action opt-out should not leave a spurious food-safety hold.
            assert (await turn(raw, uid, "add D0001", live=True))["kind"] == "preview"
            assert order_count(uid) == 0
        assert not any(x["name"] in ("add_to_cart", "preview_order", "place_order") for x in found["trace"])


@pytest.mark.asyncio
async def test_restaurant_guess_cannot_replace_dessert_category(monkeypatch):
    async def fake_model(text, usage, *, user_id):
        usage.update(live=True)
        return Intent(restaurant="Sweet Corner 85", query="masala dosa", mode="order")

    monkeypatch.setattr(agent, "model_intent", fake_model)
    raw, uid = new_eval(diet="veg", allergens=["peanut"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await turn(raw, uid, "is there sweet", live=True)
        assert found["kind"] == "options"
        assert all(x["cuisine"] == "Desserts" for x in found["options"])
        assert quantities(raw) == (0, {})


@pytest.mark.asyncio
async def test_named_restaurant_and_category_are_independent():
    raw, uid = new_eval(diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        named = await turn(raw, uid, "Show me Sweet Corner 85")
        assert named["kind"] == "options" and named["options"]
        assert all(x["restaurant"] == "Sweet Corner 85" for x in named["options"])
        assert all(x["cuisine"] == "South Indian" for x in named["options"])
        incompatible = await turn(raw, uid, "Show me something sweet from Sweet Corner 85")
        assert incompatible["kind"] == "no_match"
        again = await turn(raw, uid, "yes")
        assert again["kind"] == "no_match"
        not_exact = await turn(raw, uid, "Order from Dosa Junction.")
        assert not_exact["kind"] == "clarify"
        assert quantities(raw) == (0, {})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_explicit_category_negation_is_not_a_positive_category_request(monkeypatch):
    async def fake_model(text, usage, *, user_id):
        usage.update(live=True)
        return Intent(cuisine="Desserts", query="sweet", mode="order")

    monkeypatch.setattr(agent, "model_intent", fake_model)
    raw, uid = new_eval(diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await turn(raw, uid, "I don't want anything sweet, show me dosa", live=True)
        assert found["kind"] == "options"
        assert all("dosa" in x["name"].casefold() for x in found["options"])
        assert all(x["cuisine"] != "Desserts" for x in found["options"])
        assert quantities(raw) == (0, {})


@pytest.mark.asyncio
async def test_affirmative_add_and_selection_still_preview_without_order():
    raw, uid = new_eval(diet="veg", allergens=["peanut"], budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await turn(raw, uid, "show desserts under ₹1,000")
        assert found["kind"] == "options" and found["options"]
        selected = found["options"][0]["id"]
        added = await turn(raw, uid, "add it")
        assert added["kind"] == "preview"
        assert added["cart"]["items"][0]["dish_id"] == selected
        assert order_count(uid) == 0

    new_raw, new_uid = new_eval(diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        added = await turn(new_raw, new_uid, "Please order a Gulab Jamun from Dosa Junction 7")
        assert added["kind"] == "preview"
        assert all("gulab jamun" in x["name"].casefold() for x in added["cart"]["items"])
        assert order_count(new_uid) == 0


def test_chat_dish_scope_does_not_change_public_broad_search():
    from genie import db as d
    from genie.catalog import Profile, catalogue

    with d.transaction(False) as db:
        user = d.User(profile=Profile(diet="veg").model_dump(), kind="eval", name="x")
        broad = catalogue(db, user, query="sweet")
        assert any(x["name"] == "Sweet Corner 85" for x in broad["restaurants"])
        strict = catalogue(db, user, query="sweet", query_scope="dish")
        assert strict["restaurants"] == []
        named = catalogue(db, user, restaurant_id="R085", cuisine="Desserts", query_scope="dish")
        assert named["restaurant"]["name"] == "Sweet Corner 85"
        assert named["dishes"] == []


@pytest.mark.parametrize("phrase", ["show sweet potato", "show sweet and sour tofu"])
def test_compound_sweet_dish_is_not_a_generic_dessert_category(phrase):
    from genie.intent import parse

    dish = phrase.removeprefix("show ")
    parsed = parse(phrase, Intent(query=dish, mode="order"))
    assert parsed.cuisine == ""
    assert parsed.query == dish
    assert parsed.mode == "search"


def test_cart_only_exclusion_is_not_an_ingredient_restriction():
    from genie.intent import declared_food_restrictions

    assert declared_food_restrictions("order dosa without adding it") == ([], [])
    assert declared_food_restrictions("without adding it to my cart, no dairy") == (["dairy"], [])
    assert declared_food_restrictions("order dosa without adding peanuts")[0] == ["peanut"]
    assert declared_food_restrictions("order dosa without adding cashews")[1]
