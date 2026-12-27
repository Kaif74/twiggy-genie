"""Requested dish type is a read filter, never a relaxed dietary permission."""
import json
from pathlib import Path
from uuid import uuid4

import pytest

from genie import app as a
from genie import conversation_runtime as runtime
from genie.read_topics import requested_dish_type
from tests import turn_p2_fixtures as p
from tests.conftest import bearer
from tests.test_api_mcp import mcp_call, mcp_session, web_user
from tests.test_contextual_replies import fake_provider  # noqa: F401
from tests.test_food_declarations import basket, no_orders

DATA = Path(__file__).resolve().parents[1] / "data"
RESTAURANTS = {x["id"]: x for x in json.loads((DATA / "restaurants.json").read_text())}
DISHES = {x["id"]: x for x in json.loads((DATA / "dishes.json").read_text())}


def oracle(*, cuisine=None, maximum=499, dish_type=None, jain=False):
    return {
        did for did, dish in DISHES.items()
        if (r := RESTAURANTS[dish["restaurant_id"]])["city"] == "Bengaluru"
        and r["is_open"] and (cuisine is None or r["cuisine"] == cuisine)
        and dish["price"] <= maximum
        and (dish_type is None or dish["veg_type"] == dish_type)
        and (not jain or (dish["veg_type"] == "veg" and dish["jain_friendly"]))
    }


async def say(client, raw, view, text, selection=None):
    body = {"text": text, "request_id": uuid4().hex, "view_id": view}
    if selection is not None:
        body["selection"] = selection
    response = await client.post("/api/chat", headers=bearer(raw), json=body)
    assert response.status_code == 200, response.text
    return json.loads(response.text.splitlines()[-1])["done"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
@pytest.mark.parametrize("prompt", [
    "Jain khana under 500", "Show Jain khana under 500", "जैन खाना ५०० से कम",
])
async def test_generic_jain_hinglish_is_actual_catalogue_read(client, monkeypatch, mode, prompt):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    raw, _ = web_user(diet="nonveg", budget=5000)
    expected = oracle(jain=True)
    assert len(expected) == 140
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        answer = await say(client, raw, uuid4().hex, prompt)
        assert answer["kind"] == "options" and answer["options"], answer
        assert all(x["id"] in expected for x in answer["options"]), answer
        assert await basket(client, raw) == before
        await no_orders(client, raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
@pytest.mark.parametrize("proposal", ["missing", "correct", "wrong"])
async def test_positive_nonveg_filter_browse_refine_and_card_selection(
    client, monkeypatch, fake_provider, mode, proposal,  # noqa: F811
):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    _, model, _ = fake_provider
    if proposal == "missing":
        monkeypatch.delenv("DEEPSEEK_API_KEY")
    elif proposal == "correct":
        model.update({"cuisine": "Chinese", "mode": "search", "diet": "nonveg"})
    else:
        model.update({"cuisine": "Desserts", "query": "Gulab Jamun", "mode": "order", "quantity": 9, "diet": "veg", "spend": 9999})
    raw, _ = web_user(diet="nonveg", budget=5000)
    view = uuid4().hex
    expected = oracle(cuisine="Chinese", dish_type="nonveg")
    assert len(expected) == 12
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        answer = await say(client, raw, view, "Show non-vegetarian Chinese dishes under 500")
        assert answer["kind"] == "options" and answer["options"], answer
        assert all(x["id"] in expected for x in answer["options"]), answer
        assert await basket(client, raw) == before
        # Subsequent bare price refinement keeps the explicit type requirement,
        # even when verified/full mode would normally activate typed reads.
        expected = oracle(cuisine="Chinese", maximum=449, dish_type="nonveg")
        refined = await say(client, raw, view, "Under 450")
        assert refined["kind"] == "options" and refined["options"], refined
        assert all(x["id"] in expected for x in refined["options"]), refined
        card = refined["options"][0]
        chosen = await say(client, raw, view, "add " + card["id"],
                           {"dish_id": card["id"], "result_set_id": refined["result_set"]["id"]})
        assert chosen["kind"] == "preview", chosen
        after = await basket(client, raw)
        assert len(after["items"]) == 1 and after["items"][0]["dish_id"] == card["id"]
        assert DISHES[card["id"]]["veg_type"] == "nonveg" and after["total"] == card["price"] < 450
        await no_orders(client, raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("diet", ["veg", "eggetarian", "jain"])
async def test_requested_meat_cannot_relax_saved_profile_or_catalogue(client, diet):
    raw, _ = web_user(diet=diet, budget=5000)
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        answer = await say(client, raw, uuid4().hex, "Show nonveg Chinese dishes under ₹500")
        assert answer["kind"] in ("no_match", "clarify") and not answer.get("options"), answer
        search = await client.get("/api/restaurants", headers=bearer(raw),
                                  params={"cuisine": "Chinese", "dish_type": "nonveg", "limit": 30})
        assert search.status_code == 200 and search.json()["count"] == 0
        async with mcp_session(raw) as m:
            result = await mcp_call(m, "search_restaurants", {"cuisine": "Chinese", "dish_type": "nonveg", "limit": 30})
            assert result["count"] == 0
        assert await basket(client, raw) == before
        await no_orders(client, raw)


@pytest.mark.asyncio
async def test_explicit_type_rest_mcp_exact_oracle_and_shared_diet(client):
    owner, _ = web_user(diet="nonveg", budget=5000)
    guest, _ = web_user(diet="jain", budget=1500)
    expected = oracle(cuisine="Chinese", dish_type="nonveg")
    args = {"cuisine": "Chinese", "dish_type": "nonveg", "max_price": 499, "limit": 30}
    async with a.app.router.lifespan_context(a.app):
        response = await client.get("/api/restaurants", headers=bearer(owner), params=args)
        assert response.status_code == 200
        assert {did for r in response.json()["restaurants"] for did in r["matching_dish_ids"]} == expected
        async with mcp_session(owner) as m:
            response = await mcp_call(m, "search_restaurants", args)
            assert {did for r in response["restaurants"] for did in r["matching_dish_ids"]} == expected
            restaurant = DISHES[next(iter(expected))]["restaurant_id"]
            menu = await mcp_call(m, "get_menu", {"restaurant_id": restaurant, "dish_type": "nonveg", "max_price": 499})
            assert {x["id"] for x in menu["dishes"]} == {did for did in expected if DISHES[did]["restaurant_id"] == restaurant}
        group = (await client.post("/api/groups", headers=bearer(owner), json={})).json()
        joined = await client.post("/api/groups/join", headers=bearer(guest), json={"invite": group["invite"]})
        assert joined.status_code == 200
        cart = await basket(client, owner, group["cart_id"])
        filtered = await client.get("/api/restaurants", headers=bearer(owner), params={
            **args, "cart_id": group["cart_id"], "shared": True, "expected_revision": cart["revision"],
        })
        assert filtered.status_code == 200 and filtered.json()["count"] == 0
        assert await basket(client, owner, group["cart_id"]) == cart
        await no_orders(client, owner)
        await no_orders(client, guest)


@pytest.mark.parametrize("prompt", [
    "Don't show nonveg Chinese dishes", "No nonveg Chinese dishes",
    "Show veg and nonveg dishes", "If I ask for nonveg Chinese dishes",
    "My friend said nonveg Chinese dishes", "Show 'nonveg' Chinese dishes",
])
@pytest.mark.asyncio
async def test_ambiguous_negated_or_reported_type_never_writes(client, prompt):
    raw, _ = web_user(diet="nonveg", budget=5000)
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        answer = await say(client, raw, uuid4().hex, prompt)
        assert answer["kind"] in ("clarify", "declined", "no_match") and not answer.get("options"), answer
        assert await basket(client, raw) == before
        await no_orders(client, raw)


def test_positive_type_binding_not_inferred_by_provider_or_diet_permission(monkeypatch):
    assert requested_dish_type("Show Chinese dishes under 500") == (None, False)
    assert requested_dish_type("Show nonveg Chinese dishes") == ("nonveg", False)
    assert requested_dish_type("Could you show me Chinese non-vegetarian dishes?") == ("nonveg", False)
    assert requested_dish_type("mujhe non veg Chinese dishes chahiye") == ("nonveg", False)
    assert requested_dish_type("Show nonveg Chinese dishes without soy") == ("nonveg", False)
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
    # The public compact proposal cannot represent this literal selection
    # type. The established graph keeps it; typed read cannot silently drop it.
    assert runtime.eligible("under 450", {"browse_context": {"dish_type": "nonveg"}}) is None
    from genie.state_resolver import resolve_state
    from genie.turn_context import build_turn_context
    from genie.turn_reads import prepare_read_turn

    context = build_turn_context(p.snapshot(state={"browse_context": p.browse_raw(
        cuisine="Chinese", dish_type="nonveg", spend=499,
    )}))
    text = "under 450"
    proposal = p.proposal(p.refine_act({"money": p.set_patch(
        {"maximum": 450, "maximum_inclusive": False}, text, "money",
    )}, quote=text))
    resolution = resolve_state(proposal, context, text)
    command = prepare_read_turn(resolution, context)
    assert command.kind in ("clarify", "reject") and command.browse is None and not command.writes_allowed


@pytest.mark.parametrize(("prompt", "known", "unknown"), [
    ("No nonveg Chinese dishes", set(), set()),
    ("No non-vegetarian dishes and peanuts", {"peanut"}, set()),
    ("No nonveg Chinese dishes and no sesame", set(), {"sesame"}),
    ("I am allergic to nonveg Chinese dishes", set(), {"nonveg chinese dishes"}),
])
def test_category_negation_does_not_create_or_clear_ingredient_authority(prompt, known, unknown):
    from genie.intent import food_declaration
    declaration = food_declaration(prompt)
    assert declaration.allergens == known
    if "allergic" in prompt:
        assert declaration.unknown  # Genuine medical scope remains unresolved.
    else:
        assert declaration.unknown == unknown


@pytest.mark.asyncio
@pytest.mark.parametrize(("prompt", "cuisine"), [
    ("mujhe non veg Chinese dishes chahiye under 500", "Chinese"),
    ("नॉन वेज Chinese dishes ५०० से कम", "Chinese"),
    ("मांसाहारी खाना ५०० से कम", None),
    ("Can I get nonveg food under 500?", None),
])
async def test_multilingual_positive_type_is_browse_not_an_automatic_add(client, monkeypatch, prompt, cuisine):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
    raw, _ = web_user(diet="nonveg", budget=5000)
    expected = oracle(cuisine=cuisine, dish_type="nonveg")
    assert expected
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        answer = await say(client, raw, uuid4().hex, prompt)
        assert answer["kind"] == "options" and answer["options"], answer
        assert all(x["id"] in expected for x in answer["options"]), answer
        assert await basket(client, raw) == before
        await no_orders(client, raw)


@pytest.mark.asyncio
async def test_explicit_new_veg_filter_changes_browse_type_not_saved_profile(client, monkeypatch):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
    raw, _ = web_user(diet="nonveg", budget=5000)
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        first = await say(client, raw, view, "Show nonveg Chinese dishes under ₹500")
        assert first["kind"] == "options" and all(x["veg_type"] == "nonveg" for x in first["options"])
        second = await say(client, raw, view, "Show vegetarian Chinese dishes under ₹500")
        assert second["kind"] == "options" and all(x["veg_type"] == "veg" for x in second["options"])
        profile = await client.get("/api/me", headers=bearer(raw))
        assert profile.json()["profile"]["diet"] == "nonveg"
        assert not (await basket(client, raw))["items"]
        await no_orders(client, raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
@pytest.mark.parametrize("prompt", [
    "nonveg meaning", "show nonveg unicorn under 500",
    "show nonveg dragon fruit under 500", "show nonveg drinks under 500",
])
async def test_unknown_or_unavailable_subject_is_not_replaced_by_generic_type(client, monkeypatch, mode, prompt):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    raw, _ = web_user(diet="nonveg", budget=5000)
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        answer = await say(client, raw, uuid4().hex, prompt)
        assert answer["kind"] in ("clarify", "no_match") and not answer.get("options"), answer
        assert await basket(client, raw) == before
        await no_orders(client, raw)
