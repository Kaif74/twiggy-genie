"""Read-only fresh plural food discovery via the legacy graph / actual API."""

import pytest

from genie import app as a
from genie import db as d
from tests.test_api_mcp import web_user
from tests.test_contextual_replies import fake_provider  # noqa: F401
from tests.test_food_declarations import add, basket, no_orders, rules
from tests.test_semantic_browse import WRONG, assert_read, frame, say


def _eligible_ids(*, excluded=""):
    # Independent fixture oracle: a broad, single-item, vegetarian and
    # peanut-safe search below ₹300 must have available Delhi dishes.
    return {
        dish_id for dish_id, dish in d.DISH.items()
        if dish["veg_type"] == "veg" and "peanut" not in dish["allergens"]
        and dish["price"] < 300
        and (not excluded or excluded not in dish["name"].casefold())
        and d.REST[dish["restaurant_id"]]["city"] == "Delhi"
        and d.REST[dish["restaurant_id"]]["is_open"]
    }


@pytest.mark.parametrize("prompt,excluded", [
    ("show foods under 300", ""),
    ("Show me foods under ₹300", ""),
    ("List all foods under ₹300", ""),
    ("What foods are available under ₹300?", ""),
    ("Available foods under INR 300", ""),
    ("No biryani, any other foods under ₹300?", "biryani"),
    ("show food under 300", ""),
    ("under 300 kya available hai?", ""),
    ("Sab food options under 300 dikhao", ""),
])
@pytest.mark.asyncio
async def test_fresh_general_availability_under_budget(client, prompt, excluded):
    raw, _ = web_user(city="Delhi", diet="veg", allergens=["peanut"], budget=1500)
    oracle = _eligible_ids(excluded=excluded)
    assert oracle, "Pinned catalogue must have qualifying options"
    async with a.app.router.lifespan_context(a.app):
        prior = await say(client, raw, "show desserts under 250")
        assert prior["kind"] == "options", prior
        before = await basket(client, raw)
        before_rules = rules(raw)
        actual = await say(client, raw, prompt)
        assert actual["kind"] == "options", actual
        assert actual["options"] and all(row["id"] in oracle for row in actual["options"])
        assert_read(actual)
        current = frame(raw)
        assert current["query"] == "" and current["cuisine"] == ""
        assert current["spend"] == 299 and current["quantity"] == 1
        if excluded:
            assert current["excluded_dish"].casefold() == excluded
        assert await basket(client, raw) == before
        assert rules(raw) == before_rules
        await no_orders(client, raw)


@pytest.mark.asyncio
async def test_generic_plural_does_not_clear_existing_basket(client):
    raw, _ = web_user(city="Delhi", diet="veg", allergens=[], budget=1500)
    async with a.app.router.lifespan_context(a.app):
        assert (await add(client, raw, "D0505")).status_code == 200
        before = await basket(client, raw)
        assert before["items"]
        before_rules = rules(raw)
        actual = await say(client, raw, "show foods under 300")
        assert actual["kind"] == "options" and actual["options"], actual
        assert all(0 < row["price"] < 300 and row["veg_type"] == "veg" for row in actual["options"])
        assert_read(actual)
        assert await basket(client, raw) == before
        assert rules(raw) == before_rules
        # Clear is not an approved natural-language operation: never
        # interpret it as a generic search or mutate an existing cart.
        clear = await say(client, raw, "clear my cart")
        assert clear["kind"] == "clarify" and not clear.get("options"), clear
        assert_read(clear)
        assert await basket(client, raw) == before
        assert rules(raw) == before_rules
        await no_orders(client, raw)


@pytest.mark.parametrize("prompt,kind", [
    ("show drinks under 300", "no_match"),
    ("show quinoa foods under 300", "clarify"),
    ("show astronaut foods under 300", "clarify"),
])
@pytest.mark.asyncio
async def test_plural_generic_match_never_consumes_unsupported_subject(client, prompt, kind):
    raw, _ = web_user(city="Delhi", diet="veg", allergens=["peanut"], budget=1500)
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        reply = await say(client, raw, prompt)
        assert reply["kind"] == kind and not reply.get("options"), reply
        assert_read(reply)
        assert await basket(client, raw) == before
        await no_orders(client, raw)


@pytest.mark.asyncio
async def test_fresh_plural_ignores_unrelated_mutating_provider_proposal(client, fake_provider):  # noqa: F811
    calls, proposal, _ = fake_provider
    proposal.clear()
    proposal.update(WRONG)
    raw, _ = web_user(city="Delhi", diet="veg", allergens=["peanut"], budget=1500)
    oracle = _eligible_ids()
    assert oracle
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        before_rules = rules(raw)
        found = await say(client, raw, "show foods under 300")
        assert found["kind"] == "options" and found["options"], found
        assert all(row["id"] in oracle for row in found["options"])
        current = frame(raw)
        assert current["spend"] == 299 and current["quantity"] == 1
        assert current["query"] == "" and current["cuisine"] == ""
        assert_read(found)
        assert await basket(client, raw) == before
        assert rules(raw) == before_rules
        await no_orders(client, raw)
    assert [name for name, _ in calls] == ["interpret_meal"]
