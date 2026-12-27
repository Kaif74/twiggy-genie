"""Natural budget requests never silently cross saved/current/browse authority."""
import pytest

from genie import app as a
from genie import conversation_runtime as runtime
from genie import db as d
from genie import intent as legacy
from tests.conftest import bearer
from tests.test_api_mcp import web_user
from tests.test_food_declarations import add, basket, chat, no_orders, quote


@pytest.fixture(params=["off", "verified", "full"])
def mode(request, monkeypatch):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", request.param)
    predictions = {}
    if request.param in ("verified", "full"):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-test-key")
        monkeypatch.setenv("DEEPSEEK_MODEL", "synthetic-model")

        async def provider(body, usage, user_id, config, decode):
            value = predictions[body["messages"][-1]["content"]]
            return runtime.Interpretation(operation="budget_change", subject="", value=value)

        async def neutral_legacy(body, usage, user_id, config, decode):
            return legacy.Intent()

        monkeypatch.setattr(runtime, "request_tool", provider)
        monkeypatch.setattr(legacy, "request_tool", neutral_legacy)
    return request.param, predictions


@pytest.mark.parametrize("prompt", [
    "change my budget to 500",
    "change my budget limit to 500 rupees",
    "Could you please change my budget limit to ₹500 please?",
    "set budget 500",
    "change my budget to 500 please",
    "My budget is 500",
    "I have a budget of 500",
    "keep my budget at 500",
    "budget 500",
    "Mera budget 500 kar do",
    "मेरा बजट ५०० रुपये कर दो।",
])
@pytest.mark.asyncio
async def test_ambiguous_budget_is_scope_question_not_cart_write(client, mode, prompt):
    _, predictions = mode
    predictions[prompt] = 500
    raw, _ = web_user(budget=1500)
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        reply = await chat(client, raw, prompt)
        assert reply["kind"] == "clarify"
        assert "this order" in reply["text"].lower() and "profile" in reply["text"].lower()
        assert await basket(client, raw) == before
        await no_orders(client, raw)


@pytest.mark.parametrize(("prompt", "amount"), [
    ("set order limit to 600", 600),
    ("set cart limit to 500 rupees", 500),
    ("set order limit to ५००", 500),
    ("is order ka budget 500 kar do", 500),
    ("is order ka budget 500 rupaye kar do", 500),
    ("इस ऑर्डर की सीमा ५०० रुपये कर दो", 500),
    ("set order limit to ₹1,000", 1000),
    ("set limit 0", 0),
    ("My budget is 500 for this order", 500),
])
@pytest.mark.asyncio
async def test_explicit_literal_order_limit_is_authoritative(client, mode, prompt, amount):
    _, predictions = mode
    predictions[prompt] = amount
    raw, _ = web_user(budget=1500)
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        reply = await chat(client, raw, prompt)
        assert reply["kind"] == "cart", reply
        after = await basket(client, raw)
        assert after["order_limit"] == amount
        assert after["owner_saved_budget"] == 1500 and after["items"] == []
        assert after["revision"] == before["revision"] + 1
        await no_orders(client, raw)


@pytest.mark.parametrize("prompt", [
    "change my saved budget to 500",
    "set profile budget to 500",
    "for future orders",
])
@pytest.mark.asyncio
async def test_saved_budget_scope_has_profile_handoff_not_order_change(client, mode, prompt):
    _, predictions = mode
    predictions[prompt] = 500
    raw, _ = web_user(budget=1500)
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        response = await chat(client, raw, prompt)
        assert response["kind"] == "clarify" and "profile" in response["text"].lower()
        assert await basket(client, raw) == before
        assert (await client.get("/api/me", headers=bearer(raw))).json()["profile"]["budget"] == 1500
        await no_orders(client, raw)


@pytest.mark.parametrize("prompt", [
    "My whole order must be under ₹240",
    "Is poore order ko 240 ke under rakhna",
    "Is poore order ko 240 rupaye ke under rakhna",
    "पूरे ऑर्डर का खर्च २४० रुपये से कम रखना",
    "Mera is order ka total 240 se kam rakhna",
    "Mera order ka total 240 se kam rakhna",
    "मेरा इस ऑर्डर का कुल खर्च २४० से कम रखना।",
])
@pytest.mark.asyncio
async def test_explicit_whole_order_cap_enforced_by_ui_api_and_preview(client, mode, prompt):
    raw, _ = web_user(budget=1500)
    async with a.app.router.lifespan_context(a.app):
        reply = await chat(client, raw, prompt)
        assert reply["kind"] == "cart", reply
        initial = await basket(client, raw)
        assert initial["order_limit"] == 239
        denied = await add(client, raw, "D0160", quantity=2)
        assert denied.status_code == 409 and denied.json()["code"] == "BUDGET"
        assert (await basket(client, raw))["items"] == []
        assert (await quote(client, raw)).status_code == 409
        await no_orders(client, raw)


@pytest.mark.parametrize("prompt", [
    "My whole order must not exceed ₹240",
    "My order total should not exceed 240",
    "The total for this order cannot go above ₹240",
    "इस ऑर्डर का कुल खर्च २४० रुपये से ज्यादा नहीं होना चाहिए",
    "Mera order total 240 se zyada nahi hona chahiye",
    "Mera order ka total 240 se zyada mat karna",
    "Please ensure my order doesn't exceed ₹240",
    "I don't want my order to exceed ₹240",
    "Could you make sure that this whole cart doesn’t go over 240 rupees?",
])
@pytest.mark.asyncio
async def test_negative_comparator_enforces_positive_order_ceiling(client, mode, prompt):
    raw, _ = web_user(budget=1500)
    async with a.app.router.lifespan_context(a.app):
        response = await chat(client, raw, prompt)
        assert response["kind"] == "cart", response
        assert (await basket(client, raw))["order_limit"] == 240
        denied = await add(client, raw, "D0160", quantity=2)
        assert denied.status_code == 409 and denied.json()["code"] == "BUDGET"
        assert (await basket(client, raw))["items"] == []
        assert (await quote(client, raw)).status_code == 409
        await no_orders(client, raw)


@pytest.mark.parametrize("prompt", [
    "Don't change my budget to 240",
    "What if my whole order must not exceed 240",
    "My friend's order must not exceed 240",
    "My whole order must not exceed 240 per item",
    "My whole order must not exceed 240 and add dosa",
    "My whole order must not exceed $240",
    "My whole order must not exceed -240",
    "If I don't want my order to exceed 240",
    "My friend doesn't want my order to exceed 240",
    "Don't ensure my order does not exceed 240",
    "I don't want my order to exceed 240 per item",
])
def test_upper_bound_does_not_grant_scope_on_unsupported_commands(prompt):
    assert legacy.order_constraints(prompt) == {}


@pytest.mark.asyncio
async def test_relative_budget_uses_existing_hard_cap_not_saved_scope(client, mode):
    _, predictions = mode
    predictions.update({"set limit 500": 500, "raise order limit by 200": 200, "lower order limit by 100": 100})
    raw, _ = web_user(budget=1500)
    async with a.app.router.lifespan_context(a.app):
        absent = await chat(client, raw, "raise order limit by 200")
        assert absent["kind"] == "clarify" and (await basket(client, raw))["order_limit"] is None
        for prompt, expected in [
            ("set limit 500", 500), ("raise order limit by 200", 700), ("lower order limit by 100", 600)
        ]:
            reply = await chat(client, raw, prompt)
            assert reply["kind"] == "cart", reply
            c = await basket(client, raw)
            assert c["order_limit"] == expected and c["owner_saved_budget"] == 1500
            assert c["items"] == []
        await no_orders(client, raw)


@pytest.mark.parametrize("prompt", [
    "set order limit to -50",
    "set order limit to 500.50",
    "set order limit to $500",
    "set order limit to 500 and add dosa",
    "do not set order limit to 500",
    "change browse budget to 500",
])
@pytest.mark.asyncio
async def test_invalid_or_read_scope_budget_never_mutates_cart(client, mode, prompt):
    _, predictions = mode
    predictions[prompt] = 500
    raw, _ = web_user(budget=1500)
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        await chat(client, raw, prompt)
        assert await basket(client, raw) == before
        await no_orders(client, raw)


@pytest.mark.asyncio
async def test_lower_cap_preserves_conflicting_lines_and_invalidates_existing_quote(client, mode):
    _, predictions = mode
    predictions["set order limit to 200"] = 200
    raw, _ = web_user(budget=1500)
    async with a.app.router.lifespan_context(a.app):
        assert (await add(client, raw, "D0160")).status_code == 200
        before = await basket(client, raw)
        old = await quote(client, raw)
        token = old.json()["confirmation_id"]
        assert (await chat(client, raw, "set order limit to 200"))["kind"] == "cart"
        after = await basket(client, raw)
        assert after["items"] == before["items"] and after["order_limit"] == 200
        assert "BUDGET" in after["blockers"]
        with d.transaction(False) as db:
            assert db.get(d.Preview, d.digest(token)).stage == "stale"
        blocked = await quote(client, raw)
        assert blocked.status_code == 409
        await no_orders(client, raw)



@pytest.mark.asyncio
async def test_romanized_rupee_browse_remains_a_read_filter(client, mode):
    raw, _ = web_user(city="Bengaluru", budget=1500, diet="veg")
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        answer = await chat(client, raw, "show desserts under 200 rupaye")
        assert answer["kind"] == "options", answer
        assert answer["options"]
        assert all(item["price"] < 200 and item["cuisine"] == "Desserts" for item in answer["options"])
        assert await basket(client, raw) == before
        await no_orders(client, raw)
