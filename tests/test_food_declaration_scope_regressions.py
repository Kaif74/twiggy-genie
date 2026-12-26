"""User-authored food exclusions and ordinary conversation have separate scope.

No test confirms an order. Authoritative quote state is checked via REST/MCP
after chat reset, not just a parser or response-text assertion.
"""
import pytest

from genie import app as a
from genie import commerce as co
from genie import db as d
from genie.intent import food_declaration
from tests.conftest import bearer
from tests.test_api_mcp import mcp_call, mcp_session, web_user
from tests.test_food_declarations import add, basket, chat, no_orders, quote, rules

# Independent UAT lane E exact prompts, English and Devanagari.
BLOCKS = [
    ("I'm not allergic to dairy, but do not give me peanuts", "peanut", "D0505", "Delhi"),
    ("Do not give me peanuts", "peanut", "D0505", "Delhi"),
    ("Don't serve me peanuts", "peanut", "D0505", "Delhi"),
    ("मूंगफली मत डालना", "peanut", "D0505", "Delhi"),
    ("मुझे मूंगफली मत देना", "peanut", "D0505", "Delhi"),
    ("No biryani, लेकिन मूंगफली मत डालना", "peanut", "D0505", "Delhi"),
    ("No biryani or peanuts", "peanut", "D0505", "Delhi"),
    ("No price limit, no peanuts", "peanut", "D0505", "Delhi"),
    ("No peanuts, just food under 250", "peanut", "D0505", "Delhi"),
    ("No dairy, just desserts", "dairy", "D0160", "Bengaluru"),
    ("Allergic to peanuts, just checking", "peanut", "D0505", "Delhi"),
    ("Without adding anything with peanuts", "peanut", "D0505", "Delhi"),
    ("Show desserts under ₹250, no peanuts and without adding anything", "peanut", "D0505", "Delhi"),
    ("Could you find dessert which doesn't contain milk?", "dairy", "D0160", "Bengaluru"),
    ("Show desserts that do not contain dairy", "dairy", "D0160", "Bengaluru"),
    ("Please don't give me any food containing milk", "dairy", "D0160", "Bengaluru"),
    ("Do not serve anything with peanuts", "peanut", "D0505", "Delhi"),
    ("No peanuts", "peanut", "D0505", "Delhi"),
    ("moongfali mat daalna", "peanut", "D0505", "Delhi"),
    ("मूंगफली बिल्कुल नहीं", "peanut", "D0505", "Delhi"),
    ("Milk mat dena please", "dairy", "D0160", "Bengaluru"),
]


def stage(confirmation_id):
    with d.transaction(False) as db:
        p = db.get(d.Preview, d.digest(confirmation_id))
        assert p is not None
        return p.stage


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt,label,dish,city", BLOCKS)
async def test_exclusion_stales_prior_preview_and_survives_reset(client, prompt, label, dish, city):
    raw, _ = web_user(city=city, diet="nonveg")
    async with a.app.router.lifespan_context(a.app):
        assert (await add(client, raw, dish)).status_code == 200
        before = await basket(client, raw)
        old = await quote(client, raw)
        assert old.status_code == 200
        cid = old.json()["confirmation_id"]
        # Never send a confirmation, even stale: read persisted quote stage.
        assert stage(cid) == "first"
        result = await chat(client, raw, prompt)
        after = await basket(client, raw)
        assert result["kind"] != "preview"
        assert after["items"] == before["items"]
        assert after["revision"] == before["revision"] + 1
        assert rules(raw).get("allergens") == [label]
        assert not rules(raw).get("unverified_food_names")
        assert stage(cid) == "stale"
        assert (await client.post("/api/chat/reset", headers=bearer(raw), json={})).status_code == 200
        assert (await quote(client, raw)).json()["code"] == "ALLERGEN"
        async with mcp_session(raw) as mcp:
            answer = await mcp_call(mcp, "preview_order")
            assert not answer["ok"] and answer["code"] == "ALLERGEN"
        await no_orders(client, raw)


# Existing cart is intentionally compatible with any non-restriction: false
# persistent policies must neither stale the old quote nor prevent re-review.
NON_FOOD = [
    "No biryani, any other food under 200?",
    "No biryani",
    "No dosa, show idli under 500",
    "No drinks, show me dosa under 400",
    "You said no biryani under 100. What other food under 200?",
    "You said no biryani under100. What other food under200?",
    "No coffee, just food under 250",
    "You said \"no biryani under 100\". What other food under 200?",
    "Don't want biryani, show dosa under 400",
    "No price limit",
    "No spending cap",
    "No budget limit",
    "Without adding anything",
    "Could you please show something sweet under ₹250, without adding anything?",
    "Show desserts without adding anything to my cart",
    "Do not give me biryani",
    "I am not allergic to peanut",
    "Does this contain milk?",
    "Does this not contain milk?",
    "My friend said ‘do not give me peanuts’, but they are not eating",
    "If I were to say do not serve me peanuts, what would happen?",
    "No peanut chikki, show me dessert under 250",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", NON_FOOD)
async def test_non_food_negation_does_not_write_policy(client, prompt):
    raw, _ = web_user(city="Delhi", diet="nonveg")
    async with a.app.router.lifespan_context(a.app):
        assert (await add(client, raw, "D0505")).status_code == 200
        before = await basket(client, raw)
        old = await quote(client, raw)
        assert old.status_code == 200
        await chat(client, raw, prompt)
        after = await basket(client, raw)
        assert after == before
        assert rules(raw) == {}
        assert stage(old.json()["confirmation_id"]) == "first"
        assert (await client.post("/api/chat/reset", headers=bearer(raw), json={})).status_code == 200
        assert (await quote(client, raw)).status_code == 200
        async with mcp_session(raw) as mcp:
            assert (await mcp_call(mcp, "preview_order"))["ok"]
        await no_orders(client, raw)


@pytest.mark.parametrize("prompt,known,unknown", [
    ("No biryani, no peanuts", ["peanut"], []),
    ("No biryani under100, no peanuts", ["peanut"], []),
    ("No coffee, just food under 250", [], []),
    ("No coffee, just food under 250, no cashews", [], ["cashews"]),
    ("No coffee, but I am allergic to coffee", [], ["coffee"]),
    ("No biryani or peanuts", ["peanut"], []),
    ("No drinks, but I am allergic to cashews", [], ["cashews"]),
    ("No coffee, I am allergic to dairy", ["dairy"], []),
    ("No price limit, no peanuts", ["peanut"], []),
    ("No spending cap, no cashews", [], ["cashews"]),
    ("Show desserts under ₹250, no peanuts and without adding anything", ["peanut"], []),
    ("No drinks and no cashews", [], ["cashews"]),
    ("I am allergic to biryani", [], ["biryani"]),
    ("I cannot eat biryani due to an allergy", [], ["biryani"]),
    ("I am allergic to caffeine", [], ["caffeine"]),
    ("No sugar", [], ["sugar"]),
    ("No sesame, just desserts", [], ["sesame"]),
    ("No peanuts, just food under 250", ["peanut"], []),
    ("No dairy, just desserts", ["dairy"], []),
    ("Allergic to peanuts, just checking", ["peanut"], []),
    ("Don’t add anything containing cashews", [], ["cashews"]),
    ("Without adding anything with peanuts", ["peanut"], []),
    ("No onion or garlic", [], ["garlic", "onion"]),
    ("No cashews", [], ["cashews"]),
    ("कद्दू मत डालना", [], ["कद्दू"]),
    ("No biryani, लेकिन मूंगफली मत डालना", ["peanut"], []),
    ("Don't give me cashews", [], ["cashews"]),
    ("Show desserts that do not contain dairy", ["dairy"], []),
    ("What desserts don't contain milk?", ["dairy"], []),
    ("Can I have a dessert that does not contain milk?", ["dairy"], []),
    ("My friend said “Do not give me peanuts”, but they are not eating", [], []),
    ("If I say no peanuts, is that possible?", [], []),
    ("No peanut chikki, show desserts", [], []),
    ("Does this contain milk?", [], []),
    ("I am not allergic to dairy", [], []),
    ("Peanuts do not give me hives", [], []),
    ("If I were allergic to peanuts, would this be safe?", [], []),
])
def test_food_scope_parser_controls(prompt, known, unknown):
    result = food_declaration(prompt)
    assert sorted(result.allergens) == known
    assert sorted(result.unknown) == unknown


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", [
    "Could you find dessert which doesn't contain milk?",
    "Show desserts that do not contain dairy",
])
async def test_negative_containment_browse_has_no_dairy_or_mutation(client, prompt):
    raw, _ = web_user(city="Bengaluru", diet="veg")
    async with a.app.router.lifespan_context(a.app):
        reply = await chat(client, raw, prompt)
        # There are compatible peanut chikki SKUs in the fixture. The user
        # has no peanut restriction, so the request should not be refused.
        assert reply["kind"] == "options"
        assert reply["options"] and all("dairy" not in x["allergens"] for x in reply["options"])
        assert rules(raw).get("allergens") == ["dairy"]
        assert not (await basket(client, raw))["items"]
        assert (await add(client, raw, "D0160")).json()["code"] == "ALLERGEN"
        await no_orders(client, raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt,label", [
    ("No drinks, but I am allergic to cashews", "cashews"),
    ("No spending cap, no cashews", "cashews"),
    ("No sesame, just desserts", "sesame"),
    ("Don’t add anything containing cashews", "cashews"),
    ("No drinks and no cashews", "cashews"),
    ("I am allergic to biryani", "biryani"),
    ("I cannot eat biryani due to an allergy", "biryani"),
    ("कद्दू मत डालना", "कद्दू"),
])
async def test_unknown_true_scope_and_exact_correction(client, prompt, label):
    raw, _ = web_user(city="Delhi", diet="nonveg", allergens=["dairy"])
    async with a.app.router.lifespan_context(a.app):
        assert (await add(client, raw, "D0505")).status_code == 200
        before = await basket(client, raw)
        old = await quote(client, raw)
        assert old.status_code == 200
        await chat(client, raw, prompt)
        after = await basket(client, raw)
        assert after["items"] == before["items"]
        assert after["revision"] == before["revision"] + 1
        assert rules(raw)["unverified_food_names"] == [label]
        assert stage(old.json()["confirmation_id"]) == "stale"
        await client.post("/api/chat/reset", headers=bearer(raw), json={})
        assert (await quote(client, raw)).json()["code"] == "UNVERIFIED_ALLERGEN"
        async with mcp_session(raw) as mcp:
            assert (await mcp_call(mcp, "preview_order"))["code"] == "UNVERIFIED_ALLERGEN"
        await chat(client, raw, "clear unverified restriction: " + label)
        assert not rules(raw).get("unverified_food_names")
        assert (await quote(client, raw)).status_code == 200
        with d.transaction(False) as db:
            assert d.identify(db, raw).profile["allergens"] == ["dairy"]
        await no_orders(client, raw)


@pytest.mark.asyncio
async def test_price_scope_optout_preserves_existing_hard_limit_and_known_safety(client):
    raw, _ = web_user(city="Delhi", diet="nonveg")
    async with a.app.router.lifespan_context(a.app):
        with d.transaction() as db:
            co.change(db, d.identify(db, raw), operation="restrict", constraints={"max_total": 200})
        await chat(client, raw, "No dairy")
        before = rules(raw)
        assert before["max_total"] == 200
        assert before["allergens"] == ["dairy"]
        await chat(client, raw, "No price limit")
        assert rules(raw) == before
        await chat(client, raw, "No spending cap, no peanuts")
        assert rules(raw)["max_total"] == 200
        assert rules(raw)["allergens"] == ["dairy", "peanut"]
        assert not rules(raw).get("unverified_food_restriction")
        await no_orders(client, raw)


@pytest.mark.asyncio
async def test_guest_multilingual_serving_exclusion_applies_to_shared_quote(client):
    host, _ = web_user(city="Delhi", diet="nonveg")
    guest, _ = web_user(city="Delhi", diet="nonveg")
    async with a.app.router.lifespan_context(a.app):
        group = (await client.post("/api/groups", headers=bearer(host), json={})).json()
        cid = group["cart_id"]
        assert (await client.post("/api/groups/join", headers=bearer(guest), json={
            "invite": group["invite"],
        })).status_code == 200
        assert (await add(client, host, "D0505", shared=True, cart_id=cid)).status_code == 200
        old = await quote(client, host, cid)
        assert old.status_code == 200
        await chat(client, guest, "No biryani, लेकिन मूंगफली मत डालना", cid)
        assert rules(guest, cid)["allergens"] == ["peanut"]
        assert not rules(guest, cid).get("unverified_food_names")
        assert stage(old.json()["confirmation_id"]) == "stale"
        assert (await quote(client, host, cid)).json()["code"] == "ALLERGEN"
        async with mcp_session(host) as mcp:
            assert (await mcp_call(mcp, "preview_order", {"cart_id": cid}))["code"] == "ALLERGEN"
        await no_orders(client, host)
        await no_orders(client, guest)
