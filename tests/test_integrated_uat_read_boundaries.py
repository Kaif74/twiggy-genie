"""Composed cross-track regressions: actual auth graph, policy, and options.

No final confirmation or real provider. Revision and result-set assertions
distinguish a correct read from a false durable policy or hidden mutation.
"""
import pytest

from genie import app as a
from genie import db as d
from genie.catalog import catalogue
from tests.conftest import bearer
from tests.test_api_mcp import mcp_call, mcp_session, web_user
from tests.test_contextual_replies import fake_provider  # noqa: F401
from tests.test_food_declaration_scope_regressions import stage
from tests.test_food_declarations import add, basket, no_orders, quote, rules
from tests.test_semantic_browse import WRONG, assert_read, frame, say, unchanged


@pytest.mark.parametrize("prompt,exclude", [
    ("No biryani, any other food under ₹200?", "biryani"),
    ("You said no biryani under 100. What other food under 200?", None),
    ("You said no biryani under100. What other food under200?", None),
])
@pytest.mark.parametrize("mode", ["offline", "wrong"])
@pytest.mark.asyncio
async def test_actual_biryani_rejection_and_prior_result_echo(client, fake_provider, monkeypatch, prompt, exclude, mode):  # noqa: F811
    _, model, _ = fake_provider
    model.update(WRONG)
    if mode == "offline":
        monkeypatch.delenv("DEEPSEEK_API_KEY")
    raw, _ = web_user(city="Delhi", diet="veg", allergens=["peanut"], budget=500)
    async with a.app.router.lifespan_context(a.app):
        first = await say(client, raw, "biryani under 100 hai kya?")
        assert first["kind"] == "no_match"
        out = await say(client, raw, prompt)
        assert out["kind"] == "options" and out["options"], out
        task = frame(raw)
        assert task["query"] == "" and task["cuisine"] == "" and task["spend"] == 199
        if exclude:
            assert task["excluded_dish"].casefold() == exclude
            assert all(exclude not in row["name"].casefold() for row in out["options"])
        assert all(row["veg_type"] == "veg" and "peanut" not in row["allergens"]
                   and row["price"] <= 199 for row in out["options"])
        assert rules(raw) == {}
        assert_read(out)
        await unchanged(client, raw, 0)


@pytest.mark.asyncio
async def test_all_roles_on_composed_read_only_request(client, fake_provider):  # noqa: F811
    _, model, _ = fake_provider
    model.update(WRONG)
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=500)
    async with a.app.router.lifespan_context(a.app):
        prompt = "Show desserts under ₹250 with at least 4.8 rating, within 30 minutes, no peanuts, without adding anything"
        reply = await say(client, raw, prompt)
        actual = frame(raw)
        assert actual["cuisine"] == "Desserts" and actual["query"] == ""
        assert actual["spend"] == 249 and actual["quantity"] == 1
        assert actual["minutes"] == 30 and actual["min_dish_rating"] == 4.8
        assert rules(raw)["allergens"] == ["peanut"]
        assert not rules(raw).get("unverified_food_restriction")
        with d.transaction(False) as db:
            user = d.identify(db, raw)
            cart = db.get(d.Cart, user.id)
            oracle = catalogue(db, user, query="", cuisine="Desserts", max_price=249,
                               min_dish_rating=4.8, max_eta=30, quantity=1,
                               cart_id=cart.id, expected_revision=cart.revision,
                               query_scope="dish", limit=30)
            eligible = {did for restaurant in oracle["restaurants"] for did in restaurant["matching_dish_ids"]}
        if eligible:
            assert reply["kind"] == "options" and reply["options"], reply
            assert all(x["id"] in eligible and x["rating"] >= 4.8 and x["price"] <= 249
                       and x["eta_minutes"] <= 30 and "peanut" not in x["allergens"]
                       for x in reply["options"])
        else:
            assert reply["kind"] == "no_match" and not reply.get("options")
        assert_read(reply)
        await unchanged(client, raw, 1)
        # English auxiliary "Do" is not Hindi two; prior category, ETA,
        # rating and real policy survive a pure price refinement.
        nxt = await say(client, raw, "Do you have anything under ₹160?")
        actual = frame(raw)
        assert actual["cuisine"] == "Desserts" and actual["quantity"] == 1
        assert actual["spend"] == 159 and actual["minutes"] == 30 and actual["min_dish_rating"] == 4.8
        assert nxt["kind"] in ("options", "no_match"), nxt
        assert all(x["cuisine"] == "Desserts" and x["rating"] >= 4.8 and x["price"] <= 159
                   and x["eta_minutes"] <= 30 and "peanut" not in x["allergens"]
                   for x in nxt.get("options", []))
        await unchanged(client, raw, 1)


@pytest.mark.asyncio
async def test_unavailable_topic_with_ranking_never_broadens_offer(client):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=500)
    async with a.app.router.lifespan_context(a.app):
        assert (await say(client, raw, "Show desserts under ₹250"))["kind"] == "options"
        reply = await say(client, raw, "Show me cold coffee under ₹200 with at least 4.8 stars, not the cheapest")
        actual = frame(raw)
        assert actual["topic_status"] == "unavailable" and actual["query"] == "coffee"
        assert actual["min_dish_rating"] == 4.8 and actual["exclude_cheapest"]
        assert reply["kind"] == "no_match" and not reply.get("options"), reply
        again = await say(client, raw, "yes")
        assert again["kind"] in ("no_match", "clarify") and not again.get("options"), again
        assert rules(raw) == {}
        await unchanged(client, raw, 0)


@pytest.mark.asyncio
async def test_cheapest_only_refinement_preserves_grounded_topic_and_actual_floor(client):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=500)
    async with a.app.router.lifespan_context(a.app):
        first = await say(client, raw, "Show desserts under ₹250")
        assert first["kind"] == "options"
        with d.transaction(False) as db:
            user = d.identify(db, raw)
            cart = db.get(d.Cart, user.id)
            oracle = catalogue(db, user, query="", cuisine="Desserts", max_price=249,
                               quantity=1, cart_id=cart.id, expected_revision=cart.revision,
                               query_scope="dish", limit=30)
            minimum = min(d.DISH[did]["price"] for r in oracle["restaurants"] for did in r["matching_dish_ids"])
        reply = await say(client, raw, "Not the cheapest")
        actual = frame(raw)
        assert actual["cuisine"] == "Desserts" and actual["spend"] == 249 and actual["exclude_cheapest"]
        assert actual["excluded_cheapest_price"] == minimum
        assert reply["kind"] == "options" and reply["options"]
        assert all(x["cuisine"] == "Desserts" and minimum < x["price"] <= 249 for x in reply["options"])
        await unchanged(client, raw, 0)


@pytest.mark.asyncio
async def test_declared_policy_before_masked_topic_and_ranking_in_existing_cart(client, fake_provider):  # noqa: F811
    _, model, _ = fake_provider
    model.update(WRONG)
    raw, _ = web_user(city="Delhi", diet="nonveg", budget=500)
    async with a.app.router.lifespan_context(a.app):
        assert (await add(client, raw, "D0505")).status_code == 200
        old = await quote(client, raw)
        assert old.status_code == 200
        before = await basket(client, raw)
        reply = await say(client, raw, "No biryani, लेकिन मूंगफली मत डालना")
        assert reply["kind"] != "preview"
        after = await basket(client, raw)
        assert after["items"] == before["items"] and after["revision"] == before["revision"] + 1
        assert rules(raw)["allergens"] == ["peanut"] and not rules(raw).get("unverified_food_names")
        assert stage(old.json()["confirmation_id"]) == "stale"
        await client.post("/api/chat/reset", headers=bearer(raw), json={})
        assert (await quote(client, raw)).json()["code"] == "ALLERGEN"
        async with mcp_session(raw) as mcp:
            assert (await mcp_call(mcp, "preview_order"))["code"] == "ALLERGEN"
        await no_orders(client, raw)


@pytest.mark.parametrize("prompt,field", [
    ("Show me food under ₹200 with at least 4.5 rating", "min_dish_rating"),
    ("What food is available under ₹200 with restaurant rating at least 4.5", "min_restaurant_rating"),
])
@pytest.mark.asyncio
async def test_explicit_generic_new_scope_with_rating_does_not_keep_old_dessert(client, prompt, field):
    raw, _ = web_user(city="Delhi", diet="veg", budget=500)
    async with a.app.router.lifespan_context(a.app):
        assert (await say(client, raw, "Show desserts under ₹1"))["kind"] == "no_match"
        answer = await say(client, raw, prompt)
        task = frame(raw)
        assert task["query"] == "" and task["cuisine"] == "" and task["spend"] == 199
        assert task[field] == 4.5 and task["quantity"] == 1
        assert answer["kind"] in ("options", "no_match"), answer
        for item in answer.get("options", []):
            assert item["price"] <= 199
            value = item["rating"] if field == "min_dish_rating" else d.REST[item["restaurant_id"]]["rating"]
            assert value >= 4.5
        assert_read(answer)
        assert rules(raw) == {}
        await unchanged(client, raw, 0)


@pytest.mark.asyncio
async def test_ack_after_no_match_keeps_prior_biryani_for_price_refinement(client):
    raw, _ = web_user(city="Chennai", diet="veg", budget=5000)
    async with a.app.router.lifespan_context(a.app):
        first = await say(client, raw, "Show me biryani under ₹100")
        assert first["kind"] == "no_match"
        prior = frame(raw)
        ack = await say(client, raw, "Hmm, okay")
        assert ack["kind"] == "clarify" and not ack.get("options")
        assert frame(raw) == prior
        follow = await say(client, raw, "Under ₹200 instead?")
        actual = frame(raw)
        assert actual["query"].casefold() == "biryani" and actual["spend"] == 199
        assert follow["kind"] == "options" and follow["options"], follow
        assert all("biryani" in item["name"].casefold() and item["price"] <= 199 for item in follow["options"])
        await unchanged(client, raw, 0)


@pytest.mark.parametrize("prompt", ["Raise it to ₹200", "Can you increase it to ₹200?"])
@pytest.mark.asyncio
async def test_referential_validated_price_change_retains_dessert_filter(client, prompt):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=5000)
    async with a.app.router.lifespan_context(a.app):
        assert (await say(client, raw, "Show desserts under ₹100"))["kind"] == "no_match"
        answer = await say(client, raw, prompt)
        actual = frame(raw)
        assert actual["cuisine"] == "Desserts" and actual["spend"] == 200
        assert answer["kind"] == "options" and answer["options"], answer
        assert all(item["cuisine"] == "Desserts" and item["price"] <= 200 for item in answer["options"])
        answer = await say(client, raw, "Maximum ₹190")
        assert frame(raw)["cuisine"] == "Desserts" and frame(raw)["spend"] == 190
        assert answer["kind"] == "options" and answer["options"]
        assert all(item["cuisine"] == "Desserts" and item["price"] <= 190 for item in answer["options"])
        await unchanged(client, raw, 0)


@pytest.mark.parametrize("prompt,cheapest", [
    ("Something a little more expensive", True),
    ("More expensive than the first one", False),
])
@pytest.mark.asyncio
async def test_unsupported_relative_price_clarifies_without_erasing_read_frame(client, prompt, cheapest):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=5000)
    async with a.app.router.lifespan_context(a.app):
        assert (await say(client, raw, "Show desserts under 250"))["kind"] == "options"
        if cheapest:
            assert (await say(client, raw, "Cheap but not the cheapest"))["kind"] == "options"
        previous = frame(raw)
        answer = await say(client, raw, prompt)
        assert answer["kind"] == "clarify" and not answer.get("options")
        assert frame(raw) == previous
        refined = await say(client, raw, "Under 160")
        task = frame(raw)
        assert task["cuisine"] == "Desserts" and task["spend"] == 159
        assert task["exclude_cheapest"] is cheapest
        assert refined["kind"] in ("options", "no_match"), refined
        assert all(x["cuisine"] == "Desserts" and x["price"] <= 159 for x in refined.get("options", []))
        await unchanged(client, raw, 0)


@pytest.mark.parametrize("mode", ["offline", "correct", "wrong"])
@pytest.mark.asyncio
async def test_generic_topic_with_combined_valid_rating_and_eta_masks(client, fake_provider, monkeypatch, mode):  # noqa: F811
    _, model, _ = fake_provider
    if mode == "offline":
        monkeypatch.delenv("DEEPSEEK_API_KEY")
    raw, _ = web_user(city="Delhi", diet="veg", budget=500)
    async with a.app.router.lifespan_context(a.app):
        model.update({"mode": "search", "cuisine": "Desserts", "spend": 0})
        assert (await say(client, raw, "Show desserts under ₹1"))["kind"] == "no_match"
        model.clear()
        model.update({"mode": "search", "spend": 199, "minutes": 60} if mode == "correct" else WRONG)
        answer = await say(client, raw, "What food is available under ₹200 with at least 4.5 rating and within 60 minutes?")
        task = frame(raw)
        assert task["query"] == "" and task["cuisine"] == "" and task["spend"] == 199
        assert task["quantity"] == 1 and task["minutes"] == 60 and task["min_dish_rating"] == 4.5
        assert answer["kind"] == "options" and answer["options"], answer
        assert all(x["price"] <= 199 and x["rating"] >= 4.5 and x["eta_minutes"] <= 60 for x in answer["options"])
        assert_read(answer)
        await unchanged(client, raw, 0)


@pytest.mark.asyncio
async def test_true_new_unknown_topic_not_confused_with_relative_price_control(client):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=500)
    async with a.app.router.lifespan_context(a.app):
        await say(client, raw, "Show desserts under ₹250")
        answer = await say(client, raw, "Show frobnitz under ₹200")
        actual = frame(raw)
        assert answer["kind"] == "clarify" and not answer.get("options")
        assert actual["topic_status"] == "unresolved" and actual["cuisine"] == ""
        assert actual["spend"] == 199
        await unchanged(client, raw, 0)


@pytest.mark.asyncio
async def test_unknown_ingredient_and_new_delivery_rating_clause_hold_only_true_label(client):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=500)
    async with a.app.router.lifespan_context(a.app):
        assert (await add(client, raw, "D0160")).status_code == 200
        before = await basket(client, raw)
        old = await quote(client, raw)
        assert old.status_code == 200
        reply = await say(client, raw, "Show desserts no more than ₹250, no cashews, delivery within half an hour and at least 4.8 stars")
        assert reply["kind"] == "clarify"
        assert rules(raw)["unverified_food_names"] == ["cashews"]
        assert stage(old.json()["confirmation_id"]) == "stale"
        after = await basket(client, raw)
        assert after["items"] == before["items"] and after["revision"] == before["revision"] + 1
        await client.post("/api/chat/reset", headers=bearer(raw), json={})
        assert (await quote(client, raw)).json()["code"] == "UNVERIFIED_ALLERGEN"
        async with mcp_session(raw) as mcp:
            assert (await mcp_call(mcp, "preview_order"))["code"] == "UNVERIFIED_ALLERGEN"
        await say(client, raw, "clear unverified restriction: cashews")
        assert not rules(raw).get("unverified_food_names")
        assert (await quote(client, raw)).status_code == 200
        await no_orders(client, raw)


@pytest.mark.parametrize("prompt,label", [
    ("No peanuts, delivery within thirty minutes, show food", "peanut"),
    ("No dairy, rating at least 4.8, show desserts", "dairy"),
])
@pytest.mark.asyncio
async def test_known_ingredient_then_positive_numeric_clause_never_adds_unknown_hold(client, prompt, label):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=500)
    async with a.app.router.lifespan_context(a.app):
        # Known-allergen-free fixture, quote should remain usable after
        # creating a new compatible restriction and discarding stale quote.
        assert (await add(client, raw, "D0001")).status_code == 200
        old = await quote(client, raw)
        assert old.status_code == 200
        await say(client, raw, prompt)
        assert rules(raw)["allergens"] == [label]
        assert not rules(raw).get("unverified_food_names")
        assert stage(old.json()["confirmation_id"]) == "stale"
        await client.post("/api/chat/reset", headers=bearer(raw), json={})
        assert (await quote(client, raw)).status_code == 200
        async with mcp_session(raw) as mcp:
            assert (await mcp_call(mcp, "preview_order"))["ok"]
        await no_orders(client, raw)


@pytest.mark.asyncio
async def test_two_real_unknowns_with_delivery_clause_keep_exact_scoped_clear(client):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=500)
    async with a.app.router.lifespan_context(a.app):
        await say(client, raw, "No cashews, delivery within 30 minutes, no sesame")
        assert rules(raw)["unverified_food_names"] == ["cashews", "sesame"]
        await say(client, raw, "clear unverified restriction: cashews")
        assert rules(raw)["unverified_food_names"] == ["sesame"]
        await say(client, raw, "clear unverified restriction: sesame")
        assert not rules(raw).get("unverified_food_names")
        await no_orders(client, raw)


@pytest.mark.asyncio
async def test_invalid_attached_eta_clarifies_without_erasing_or_misreading_price(client):
    raw, _ = web_user(city="Delhi", diet="veg", budget=500)
    async with a.app.router.lifespan_context(a.app):
        await say(client, raw, "Show desserts under ₹1")
        prior = frame(raw)
        answer = await say(client, raw, "What food is available under ₹200 with at least 4.5 rating and within60 minutes?")
        assert answer["kind"] == "clarify" and not answer.get("options")
        assert frame(raw) == prior and rules(raw) == {}
        await unchanged(client, raw, 0)
