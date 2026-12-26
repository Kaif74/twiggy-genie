"""Cart actions depend on user-grounded operation, target and amounts, not inference."""
import pytest

from genie import agent
from genie import app as app_mod
from genie import db as d
from genie.intent import Intent
from tests.conftest import bearer
from tests.test_agent import cart_for, new_eval, order_count, quantities, turn
from tests.test_api_mcp import web_user
from tests.test_contextual_replies import chat, fake_provider  # noqa: F401


@pytest.mark.parametrize("phrase", [
    "Dosa nahi chahiye", "Mujhe dosa nahin chahiye", "Add a dosa mat karna",
    "Order dosa nahi karna", "Dosa mat add karo", "Isko 2 mat karo",
    "Add -2 vada pav from Dosa Cafe 21", "Add 1.5 vada pav from Dosa Cafe 21",
    "Add 0 vada pav from Dosa Cafe 21", "Add 101 vada pav from Dosa Cafe 21",
    "Add one Vada Pav and one Bhel Puri from Dosa Cafe 21",
    "Order D9999 please", "Order one unicorn steak", "Order dosa from Annapurna Cafe",
    "Add one Vada Pav from Dosa Cafe 21 but do not exceed ₹10",
    "Add one Vada Pav from Dosa Cafe 21 under ₹500 but cap it at ₹50",
    "Add one Vada Pav from Dosa Cafe 21 under ₹500 unless I say no",
    "Add one Vada Pav from Dosa Cafe 21 under ₹500 but I changed my mind",
    "Add one Vada Pav from Dosa Cafe 21 under ₹500 but do nothing yet",
    "Add one Vada Pav from Dosa Cafe 21 under ₹500 only if I confirm later",
    "Add Vada Pav from Dosa Cafe 21 under ₹500 only after I confirm",
    "In the demo, add one Vada Pav from Dosa Cafe 21",
    "If I later type this, add one Vada Pav from Dosa Cafe 21",
    "Suppose I said, add one Vada Pav from Dosa Cafe 21",
    "I was going to say, add one Vada Pav from Dosa Cafe 21",
    "For example, order one Vada Pav from Dosa Cafe 21",
    "What if I said: Add one Vada Pav from Dosa Cafe 21",
    "Add one Vada Pav from Dosa Cafe 21 under fifty",
    "Add one Vada Pav from Dosa Cafe 21 under ₹500 but under ₹92.50",
])
@pytest.mark.asyncio
async def test_no_unintended_cart_mutation_on_invalid_or_negated_actions(phrase, monkeypatch):
    async def wrong_model(text, usage, **kwargs):
        return Intent(mode="order", query="dosa", quantity=1, spend=1000)

    monkeypatch.setattr(agent, "model_intent", wrong_model)
    raw, uid = new_eval(city="Delhi")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        response = await turn(raw, uid, phrase, live=True)
        assert quantities(raw) == (0, {}), response
        assert order_count(uid) == 0
        assert response["kind"] != "preview"


@pytest.mark.asyncio
async def test_model_cannot_authorize_quantity_or_spend(monkeypatch):
    async def wrong_model(text, usage, **kwargs):
        return Intent(mode="order", query="dosa", cuisine="South Indian", quantity=9, spend=9000)

    monkeypatch.setattr(agent, "model_intent", wrong_model)
    raw, uid = new_eval(city="Delhi", budget=2000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        response = await turn(raw, uid, "Add Vada Pav from Dosa Cafe 21", live=True)
        assert response["kind"] == "preview", response
        assert quantities(raw) == (92, {"D0505": 1})
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).rules.get("max_total") is None
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_compound_quantity_is_atomic_and_hindi_followups_use_exact_line():
    raw, uid = new_eval(city="Delhi", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        reply = await turn(raw, uid, "Add one vada pav from Dosa Cafe 21 aur isko 2 kardena")
        assert reply["kind"] == "preview", reply
        assert quantities(raw) == (184, {"D0505": 2})
        for phrase in ["Isko 2 kardo", "isko do kar do", "इसको २ कर दो"]:
            assert (await turn(raw, uid, phrase))["kind"] == "preview"
            assert quantities(raw) == (184, {"D0505": 2})
        assert (await turn(raw, uid, "Add one more vada pav?"))["kind"] == "preview"
        assert quantities(raw) == (276, {"D0505": 3})
        assert (await turn(raw, uid, "double it"))["kind"] == "preview"
        assert quantities(raw) == (552, {"D0505": 6})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_compound_quantity_failure_leaves_no_partial_add():
    raw, uid = new_eval(city="Delhi", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "set limit 119")
        reply = await turn(raw, uid, "Add one vada pav from Dosa Cafe 21 aur isko 2 kardena")
        assert reply["kind"] in ("blocked", "no_match", "clarify"), reply
        assert quantities(raw) == (0, {})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_add_one_more_preserves_existing_variant_and_exact_requested_variant():
    raw, uid = new_eval()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        reply = await turn(raw, uid, "Order one Vada Pav (Large) from Urban Junction 109")
        assert reply["kind"] == "preview", reply
        assert quantities(raw) == (92, {"D2712": 1})
        reply = await turn(raw, uid, "Add one more vada pav under 300")
        assert reply["kind"] == "preview", reply
        assert quantities(raw) == (184, {"D2712": 2})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_explicit_ordinal_selects_displayed_dish_not_model_guess(monkeypatch):
    async def wrong_model(text, usage, **kwargs):
        return Intent(mode="order", query="Pani Puri", quantity=9)

    monkeypatch.setattr(agent, "model_intent", wrong_model)
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        response = await turn(raw, uid, "Show me desserts under 250")
        assert response["kind"] == "options"
        second = response["options"][1]
        reply = await turn(raw, uid, "Get me the second one", live=True)
        assert reply["kind"] == "preview", reply
        assert quantities(raw) == (second["price"], {second["id"]: 1})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_new_dish_does_not_inherit_an_unrelated_browse_cap():
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "Show me desserts under 160"))["kind"] == "options"
        response = await turn(raw, uid, "Get me a dosa")
        assert response["kind"] == "preview", response
        assert all("dosa" in x["name"].casefold() for x in response["cart"]["items"])
        assert order_count(uid) == 0

@pytest.mark.parametrize("phrase", [
    "Dosa nahi chahiye", "Mujhe dosa nahin chahiye", "Add a dosa mat karna",
    "Order dosa nahi karna", "Dosa mat add karo", "Isko 2 mat karo",
    "इसको २ मत करो", "Make it 2, not 3",
    "Make it -2", "Make it 1.5", "Make it 0", "Make it 101",
    "Add Vada Pav under 500 and one Idli Sambar", "Add Vada Pav with extra cheese",
    "Add Vada Pav or Dosa", "Add Vada Pav under 500, one Idli Sambar",
    "Add Vada Pav under 500 and within 30 minutes and one Idli Sambar",
    "Add another Vada Pav aur isko 2 kardo",
    "Swap Vada Pav for Dosa under 500 and add Idli Sambar",
    "Swap Vada Pav for Dosa under 500, one Idli Sambar",
])
@pytest.mark.asyncio
async def test_ambiguous_and_negated_edits_preserve_existing_cart(phrase, monkeypatch):
    async def wrong_model(text, usage, **kwargs):
        return Intent(mode="order", query="dosa", quantity=9, spend=9000)

    monkeypatch.setattr(agent, "model_intent", wrong_model)
    raw, uid = new_eval(budget=3000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "add D2712"))["kind"] == "preview"
        before = quantities(raw)
        reply = await turn(raw, uid, phrase, live=True)
        assert quantities(raw) == before, (phrase, reply)
        assert not any(x["name"] in {"add_to_cart", "preview_order", "place_order"} for x in reply["trace"])
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_exact_reported_compound_without_venue_and_hard_cap():
    raw, uid = new_eval(diet="veg", budget=2000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await turn(raw, uid, "Add one vada pav aur isko 2 kardena")
        assert first["kind"] == "preview", first
        item = first["cart"]["items"][0]
        did, price = item["dish_id"], item["unit_price"]
        assert "vada pav" in item["name"].casefold()
        assert quantities(raw) == (price * 2, {did: 2})
        assert (await turn(raw, uid, "Isko 2 kardo"))["kind"] == "preview"
        assert quantities(raw) == (price * 2, {did: 2})
        assert (await turn(raw, uid, "Add one more vada pav?"))["kind"] == "preview"
        assert quantities(raw) == (price * 3, {did: 3})
        assert (await turn(raw, uid, "increase the quantity by one"))["kind"] == "preview"
        assert quantities(raw) == (price * 4, {did: 4})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_quantity_edit_requires_unique_owned_line_and_valid_bound():
    raw, uid = new_eval(diet="veg", budget=5000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "Isko 2 kardo"))["kind"] == "clarify"
        await turn(raw, uid, "add D2712")
        await turn(raw, uid, "add D2713")
        before = quantities(raw)
        for phrase in ["Isko 2 kardo", "first one 2 kardo", "Add one more Vada Pav"]:
            result = await turn(raw, uid, phrase)
            assert result["kind"] == "clarify", result
            assert quantities(raw) == before
        # A literal current line can still be edited by exact code.
        assert (await turn(raw, uid, "make D2712 two"))["kind"] == "preview"
        assert quantities(raw) == (299, {"D2712": 2, "D2713": 1})
        assert order_count(uid) == 0


@pytest.mark.parametrize("phrase", ["Get me the second one", "Add the last option", "Add the latter", "Add 2 of these", "Order whichever is best"])
@pytest.mark.asyncio
async def test_deictic_action_never_substitutes_for_displayed_options(phrase, monkeypatch):
    async def wrong_model(text, usage, **kwargs):
        return Intent(mode="order", query="Pani Puri", quantity=9, spend=9000)

    monkeypatch.setattr(agent, "model_intent", wrong_model)
    raw, uid = new_eval(diet="veg", budget=2000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        options = (await turn(raw, uid, "Show me desserts under 250"))["options"]
        answer = await turn(raw, uid, phrase, live=True)
        if phrase in ("Get me the second one", "Add the last option"):
            choice = options[1 if phrase.startswith("Get") else -1]
            assert answer["kind"] == "preview", answer
            assert quantities(raw) == (choice["price"], {choice["id"]: 1})
        else:
            assert answer["kind"] == "clarify", answer
            assert quantities(raw) == (0, {})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_unshown_ranked_rows_are_not_selectable_and_model_browse_qty_not_authority(monkeypatch):
    async def wrong_model(text, usage, **kwargs):
        return Intent(mode="order", query="Pani Puri", quantity=9, spend=9000)

    monkeypatch.setattr(agent, "model_intent", wrong_model)
    raw, uid = new_eval(diet="veg", budget=2000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "Order Vada Pav"))["kind"] == "preview"
        before = quantities(raw)
        assert (await turn(raw, uid, "Add the second option"))["kind"] == "clarify"
        assert quantities(raw) == before
    raw2, uid2 = new_eval(diet="veg", budget=2000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        options = await turn(raw2, uid2, "Show desserts", live=True)
        assert options["kind"] == "options", options
        answer = await turn(raw2, uid2, "Add the first option")
        item = options["options"][0]
        assert answer["kind"] == "preview", answer
        assert quantities(raw2) == (item["price"], {item["id"]: 1})
        assert cart_for(uid2).rules.get("max_total") is None
        assert order_count(uid) == order_count(uid2) == 0

@pytest.mark.asyncio
async def test_api_mock_provider_cannot_change_compound_target_quantity_or_rules(client, fake_provider):  # noqa: F811
    calls, model, _ = fake_provider
    model.clear()
    model.update(query="Pani Puri", cuisine="Street Food", restaurant="Urban Junction 109",
                 mode="order", quantity=9, spend=9000)
    raw, _ = web_user(diet="veg", budget=2000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        reply = await chat(client, raw, "Add one vada pav aur isko 2 kardena", "grounded-compound-01")
        assert reply["kind"] == "preview", reply
        assert reply["usage"]["live"] is True
        assert len(calls) == 1
        basket = (await client.get("/api/cart", headers=bearer(raw))).json()
        assert len(basket["items"]) == 1
        item = basket["items"][0]
        assert "vada pav" in item["name"].casefold() and item["quantity"] == 2
        assert basket["total"] == item["unit_price"] * 2
        assert basket["budget"] == 2000 and cart_for(basket["cart_id"]).rules.get("max_total") is None
        assert (await client.get("/api/orders", headers=bearer(raw))).json() == []


@pytest.mark.asyncio
async def test_explicit_filtered_delegation_stays_grounded(monkeypatch):
    async def wrong_model(text, usage, **kwargs):
        return Intent(mode="order", query="Pani Puri", quantity=9, spend=9000)
    monkeypatch.setattr(agent, "model_intent", wrong_model)
    raw, uid = new_eval(budget=5000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result = await turn(raw, uid, "order something spicy under 300 that arrives in 30 minutes, no peanuts, I am vegetarian", live=True)
        assert result["kind"] == "preview", result
        item = result["cart"]["items"][0]
        dish = d.DISH[item["dish_id"]]
        assert item["quantity"] == 1 and dish["veg_type"] == "veg"
        assert "peanut" not in dish["allergens"] and dish["spice_level"] >= 4
        assert result["cart"]["total"] < 300 and result["cart"]["eta_minutes"] <= 30
        assert order_count(uid) == 0

@pytest.mark.asyncio
async def test_two_explicit_supported_caps_choose_stricter_total():
    raw, uid = new_eval(city="Delhi", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await turn(raw, uid, "Add Vada Pav from Dosa Cafe 21 under ₹500 but cap it at ₹100")
        assert answer["kind"] == "preview", answer
        assert quantities(raw) == (92, {"D0505": 1})
        assert cart_for(uid).rules.get("max_total") == 100
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_named_meal_for_two_uses_exact_dish_and_literal_qty(monkeypatch):
    async def wrong_model(text, usage, **kwargs):
        return Intent(mode="order", query="Pani Puri", quantity=9, spend=9000)
    monkeypatch.setattr(agent, "model_intent", wrong_model)
    raw, uid = new_eval(city="Hyderabad", diet="nonveg", budget=5000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await turn(raw, uid, "chicken biryani for two", live=True)
        assert answer["kind"] == "preview", answer
        item = answer["cart"]["items"][0]
        assert "chicken biryani" in item["name"].casefold() and item["quantity"] == 2
        assert cart_for(uid).rules.get("max_total") is None and order_count(uid) == 0
        previous = quantities(raw)
        assert (await turn(raw, uid, "if I said chicken biryani for two", live=True))["kind"] == "clarify"
        assert quantities(raw) == previous


@pytest.mark.parametrize("phrase", [
    "Order dessert under 500 but cap it at 50",
    "Order from Dosa Cafe 21 under 500 but cap it at 50",
])
@pytest.mark.asyncio
async def test_broad_explicit_order_to_browse_respects_all_caps(phrase):
    raw, uid = new_eval(city="Delhi", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await turn(raw, uid, phrase)
        assert answer["kind"] in ("no_match", "clarify"), answer
        assert (await turn(raw, uid, "add it"))["kind"] == "clarify"
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.asyncio
async def test_comma_grouped_cap_with_explicit_venue():
    raw, uid = new_eval(city="Delhi", budget=2000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await turn(raw, uid, "Order Vada Pav from Dosa Cafe 21 under ₹1,000")
        assert answer["kind"] == "preview", answer
        assert quantities(raw) == (92, {"D0505": 1})
        assert cart_for(uid).rules.get("max_total") == 999
        assert order_count(uid) == 0


@pytest.mark.parametrize("phrase", ["for two", "something spicy for two", "show chicken biryani for two", "don't add chicken biryani for two"])
@pytest.mark.asyncio
async def test_servings_phrase_does_not_make_browse_or_generic_mutating(phrase, monkeypatch):
    async def wrong_model(text, usage, **kwargs):
        return Intent(mode="order", query="chicken biryani", quantity=9, spend=9000)
    monkeypatch.setattr(agent, "model_intent", wrong_model)
    raw, uid = new_eval(city="Hyderabad", budget=5000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await turn(raw, uid, phrase, live=True)
        assert answer["kind"] in ("options", "clarify", "no_match"), answer
        assert quantities(raw) == (0, {}) and order_count(uid) == 0
