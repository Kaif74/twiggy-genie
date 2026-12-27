"""Catalogue-qualified plural food topics retain the authored INR bounds."""
import json
from pathlib import Path
from uuid import uuid4

import pytest

from genie import app as a
from genie.money import parse_browse_quantity, parse_money
from tests.conftest import bearer
from tests.test_api_mcp import mcp_call, mcp_session, web_user
from tests.test_contextual_replies import fake_provider  # noqa: F401
from tests.test_food_declarations import basket, no_orders

DATA = Path(__file__).resolve().parents[1] / "data"
RESTAURANTS = {x["id"]: x for x in json.loads((DATA / "restaurants.json").read_text())}
DISHES = {x["id"]: x for x in json.loads((DATA / "dishes.json").read_text())}


def eligible(lo, hi, quantity=1):
    return {
        k for k, d in DISHES.items()
        if (r := RESTAURANTS[d["restaurant_id"]])["city"] == "Bengaluru"
        and r["cuisine"] == "Chinese" and r["is_open"] and d["veg_type"] != "nonveg"
        and lo <= d["price"] * quantity <= hi
    }


async def say(client, raw, view, prompt, selection=None):
    body = {"text": prompt, "request_id": uuid4().hex, "view_id": view}
    if selection is not None:
        body["selection"] = selection
    response = await client.post("/api/chat", headers=bearer(raw), json=body)
    assert response.status_code == 200, response.text
    return json.loads(response.text.splitlines()[-1])["done"]


@pytest.mark.parametrize(("prompt", "low", "high"), [
    ("Show Chinese dishes under 400", None, 399),
    ("Hi, show Chinese dishes under 400", None, 399),
    ("Can you show Chinese dishes under 400?", None, 399),
    ("Can I get Chinese dishes under 400?", None, 399),
    ("Don't order Chinese dishes under 400", None, 399),
    ("Can you show dishes under 400?", None, 399),
    ("Show me the number of available Chinese dishes under ₹400", None, 399),
    ("How many people, then show Chinese dishes under 400", None, 399),
    ("Chinese dishes under 400", None, 399),
    ("Show 2 Chinese dishes under 600", None, 599),
    ("Please recommend me some tasty vegetarian Chinese dishes under 400", None, 399),
    ("Show non-vegetarian Chinese dishes under 500", None, 499),
    ("Show South Indian dishes between 180 and 250", 180, 250),
    ("Show Chinese items at most 400", None, 400),
    ("Show Chinese dishes 400 se kam", None, 399),
    ("Show Chinese dishes under ４００", None, 399),
    ("Show Chinese dishes under 400 and within 30 minutes", None, 399),
    ("Show Chinese dishes under 400 and at most 2 items", None, 399),
])
def test_qualified_subject_parses_price_roles(prompt, low, high):
    result = parse_money(prompt)
    assert not result.error and result.money is not None, result
    assert (result.money.minimum, result.money.maximum, result.money.scope) == (low, high, "total")
    if prompt.startswith("Show 2"):
        assert parse_browse_quantity(prompt).quantity == 2


@pytest.mark.parametrize("prompt", [
    "quantity under 2", "number of Chinese dishes under 4",
    "less than 2 dishes", "Show Chinese dishes under 25 minutes",
    "show quantity under 2", "total number of dishes under 4",
    "show me the number of vegetarian Chinese dishes under 4",
    "maximum quantity of Chinese dishes under 4",
    "show me the number of available Chinese dishes under 4",
    "number of very tasty Chinese dishes under 4",
    "how many open Chinese dishes under 4",
])
def test_explicit_count_or_time_never_becomes_price(prompt):
    result = parse_money(prompt)
    assert result.money is None and not result.error, result


@pytest.mark.parametrize("prompt", [
    "Show Chinese dishes under four hundred", "Show Chinese dishes under $400",
    "Show Chinese dishes under 400 and maximum fifty",
    "Show Chinese dishes under 200 or over 300",
])
def test_unresolved_bound_never_silently_widens(prompt):
    result = parse_money(prompt)
    assert result.money is None and result.error, result


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
@pytest.mark.parametrize("proposal", ["missing", "correct", "wrong"])
async def test_real_card_click_keeps_bare_price_ceiling(
    client, monkeypatch, fake_provider, mode, proposal,  # noqa: F811
):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    calls, model, _ = fake_provider
    if proposal == "missing":
        monkeypatch.delenv("DEEPSEEK_API_KEY")
    elif proposal == "correct":
        model.update({"cuisine": "Chinese", "mode": "search", "spend": 400})
    else:
        model.update({"cuisine": "Desserts", "mode": "order", "query": "Pani Puri",
                      "quantity": 8, "spend": 9999})
    raw, _ = web_user(diet="eggetarian", budget=5000)
    view = uuid4().hex
    expected = eligible(0, 399)
    assert len(expected) == 46 and "D1653" not in expected
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        answer = await say(client, raw, view, "Show Chinese dishes under 400")
        assert answer["kind"] == "options" and answer["options"], answer
        assert all(x["id"] in expected and x["price"] == DISHES[x["id"]]["price"] for x in answer["options"])
        assert await basket(client, raw) == before
        # REST/MCP oracle and returned presentation must agree; search is
        # read-only and cannot add/preview anything on the customer's behalf.
        result = await client.get("/api/restaurants", headers=bearer(raw),
                                  params={"cuisine": "Chinese", "max_price": 399, "limit": 30})
        assert result.status_code == 200
        assert {d for r in result.json()["restaurants"] for d in r["matching_dish_ids"]} == expected
        async with mcp_session(raw) as m:
            result = await mcp_call(m, "search_restaurants", {"cuisine": "Chinese", "max_price": 399, "limit": 30})
            assert {d for r in result["restaurants"] for d in r["matching_dish_ids"]} == expected
        card = answer["options"][0]
        chosen = await say(client, raw, view, "add " + card["id"], {
            "dish_id": card["id"], "result_set_id": answer["result_set"]["id"],
        })
        assert chosen["kind"] == "preview", chosen
        after = await basket(client, raw)
        assert after["total"] == card["price"] < 400 and len(after["items"]) == 1
        assert after["order_limit"] == 399 and after["owner_saved_budget"] == 5000
        await no_orders(client, raw)
    if proposal != "missing":
        assert calls and calls[0][0] == "interpret_meal"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
@pytest.mark.parametrize(("prompt", "lo", "hi", "quantity"), [
    ("Show Chinese dishes between 180 and 250", 180, 250, 1),
    ("Show 2 Chinese dishes under 600", 0, 599, 2),
    ("Show 2 Chinese dishes under 400", 0, 399, 2),
])
async def test_qualified_plural_range_and_total_quantity(client, monkeypatch, mode, prompt, lo, hi, quantity):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    raw, _ = web_user(diet="eggetarian", budget=5000)
    view = uuid4().hex
    expected = eligible(lo, hi, quantity)
    async with a.app.router.lifespan_context(a.app):
        answer = await say(client, raw, view, prompt)
        if not expected:
            assert answer["kind"] == "no_match" and not answer.get("options"), answer
        else:
            assert answer["kind"] == "options" and answer["options"], answer
            assert all(x["id"] in expected for x in answer["options"])
            card = answer["options"][0]
            chosen = await say(client, raw, view, "add " + card["id"], {
                "dish_id": card["id"], "result_set_id": answer["result_set"]["id"],
            })
            assert chosen["kind"] == "preview", chosen
            after = await basket(client, raw)
            assert lo <= after["total"] <= hi and after["total"] == card["price"] * quantity
            assert after["items"][0]["quantity"] == quantity
        await no_orders(client, raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
@pytest.mark.parametrize("prompt", [
    "Hi, show Chinese dishes under 400",
    "Can you show Chinese dishes under 400?",
    "Can I get Chinese dishes under 400?",
    "Don't order Chinese dishes under 400",
])
async def test_conversation_prefix_does_not_drop_cap_or_grant_write(client, monkeypatch, mode, prompt):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    raw, _ = web_user(diet="eggetarian", budget=5000)
    view = uuid4().hex
    expected = eligible(0, 399)
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        answer = await say(client, raw, view, prompt)
        if answer["kind"] == "options":
            assert answer["options"] and all(x["id"] in expected for x in answer["options"]), answer
        else:
            # An ambiguous/negated order may safely clarify; a price-less
            # substitution or any automatic cart mutation is never a pass.
            assert answer["kind"] in ("clarify", "no_match"), answer
        assert await basket(client, raw) == before
        await no_orders(client, raw)
