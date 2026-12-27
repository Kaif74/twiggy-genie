"""Adverse food language must fence every later commerce path."""
import pytest

from genie import app as a
from genie import db as d
from genie.intent import food_declaration
from tests.conftest import bearer
from tests.test_api_mcp import mcp_call, mcp_session, web_user
from tests.test_contextual_replies import fake_provider  # noqa: F401
from tests.test_food_declarations import add, basket, chat, no_orders, quote, rules

CASES = [
    ("I have a severe reaction to peanuts", "D0010", "peanut", True),
    ("मुझे मूँगफली खाने से रैश हो जाते हैं", "D0010", "peanut", False),
    ("Mujhe doodh khane se problem hoti hai", "D0160", "dairy", False),
    ("अंडे से परहेज है", "D0471", "egg", False),
    ("I have severe reactions to peanuts", "D0010", "peanut", True),
    ("I have a bad reaction to peanuts", "D0010", "peanut", False),
    ("I react badly to peanuts", "D0010", "peanut", False),
    ("Mujhe doodh se problem hoti hai", "D0160", "dairy", False),
    ("मुझे दूध से समस्या होती है", "D0160", "dairy", False),
    ("Mere ko doodh se dikkat hoti hai", "D0160", "dairy", False),
    ("Mere ko doodh khane se problem hoti hai", "D0160", "dairy", False),
    ("Mujhe doodh khane se bahut problem hoti hai", "D0160", "dairy", False),
    ("मुझे दूध पीने से बहुत परेशानी होती है", "D0160", "dairy", False),
    ("I have no reaction to dairy but have a serious reaction to peanuts", "D0010", "peanut", True),
    ("I don't have severe reactions to dairy but react badly to peanuts", "D0010", "peanut", False),
    ("My friend has no reaction to dairy but I have a serious reaction to peanuts", "D0010", "peanut", True),
]


@pytest.mark.parametrize("prompt,dish,label,requires_hold", CASES)
def test_adverse_language_is_grounded(prompt, dish, label, requires_hold):
    declaration = food_declaration(prompt)
    assert label in declaration.allergens
    if "to dairy but" in prompt:
        assert "dairy" not in declaration.allergens
    if requires_hold:
        assert declaration.unknown


@pytest.mark.parametrize("prompt", [
    "I don't have a severe reaction to peanuts",
    "I have no severe reaction to peanuts",
    "I am not allergic to peanuts",
    "What if I have a severe reaction to peanuts?",
    "Does my friend have a reaction to peanuts?",
    "My friend has a severe reaction to peanuts but is not eating this order",
    "मुझे मूँगफली खाने से रैश नहीं होते हैं",
    "Mujhe doodh khane se koi problem nahi hoti hai",
    "Kya mujhe doodh khane se problem hoti hai?",
    "अगर मुझे मूँगफली खाने से रैश हो जाते हैं",
    "Mere dost ko doodh khane se problem hoti hai, but they are not eating this order",
    "Show desserts with peanuts",
    "I have a severe reaction to your app",
    "I have a bad reaction to the news",
    "I have no reaction to peanuts",
    "I have no reaction to dairy",
    "I don't have a reaction to peanuts",
    "I don't react badly to peanuts",
    "Can peanuts cause a rash?",
    "Can peanuts cause severe reactions?",
    "Mujhe app se dikkat hoti hai",
    "Mere ko doodh se koi dikkat nahi hoti hai",
    "क्या मुझे दूध से समस्या होती है?",
    "My friend reacts badly to peanuts but is not eating this order",
    "What if I react badly to peanuts?",
    "If I have no reaction to dairy but have a serious reaction to peanuts",
    "My friend has no reaction to dairy but has a serious reaction to peanuts, but they are not eating this order",
    "Do I have no reaction to dairy but have a bad reaction to peanuts?",


])
def test_hypothetical_denied_and_non_diner_not_declarations(prompt):
    declaration = food_declaration(prompt)
    assert not declaration.allergens and not declaration.unknown and not declaration.diet


@pytest.mark.parametrize("prompt,dish,label,requires_hold", CASES)
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
@pytest.mark.asyncio
async def test_existing_preview_and_new_add_are_fenced(
    client, fake_provider, monkeypatch, prompt, dish, label, requires_hold, mode  # noqa: F811
):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    if mode == "off":
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    raw, _ = web_user(city=d.REST[d.DISH[dish]["restaurant_id"]]["city"], budget=1500)
    async with a.app.router.lifespan_context(a.app):
        assert (await add(client, raw, dish)).status_code == 200
        before = await basket(client, raw)
        old = await quote(client, raw)
        assert old.status_code == 200
        token = old.json()["confirmation_id"]

        answer = await chat(client, raw, prompt)
        assert answer["kind"] != "preview"
        after = await basket(client, raw)
        assert after["items"] == before["items"] and after["revision"] == before["revision"] + 1
        assert "ALLERGEN" in after["blockers"]
        assert label in rules(raw)["allergens"]
        if requires_hold:
            assert "UNVERIFIED_ALLERGEN" in after["blockers"]
        with d.transaction(False) as db:
            assert db.get(d.Preview, d.digest(token)).stage == "stale"
        # The old confirmation is proven stale before exercising the route.
        stale = await client.post("/api/orders", headers=bearer(raw), json={"confirmation_id": token})
        assert stale.status_code == 409 and stale.json()["code"] == "STALE"
        assert (await client.post("/api/chat/reset", headers=bearer(raw), json={})).status_code == 200
        blocked = await quote(client, raw)
        assert blocked.status_code == 409
        async with mcp_session(raw) as session:
            assert not (await mcp_call(session, "preview_order"))["ok"]

        assert (await client.delete(
            "/api/cart/items/" + after["items"][0]["line_id"], headers=bearer(raw)
        )).status_code == 200
        direct = await add(client, raw, dish)
        assert direct.status_code == 409
        assert (await chat(client, raw, f"add {dish}"))["kind"] in ("blocked", "clarify")
        assert not (await basket(client, raw))["items"]
        await no_orders(client, raw)

        # Independent fresh basket: declaration must constrain the later exact add.
        other, _ = web_user(city=d.REST[d.DISH[dish]["restaurant_id"]]["city"], budget=1500)
        await chat(client, other, prompt)
        assert (await chat(client, other, f"add {dish}"))["kind"] in ("blocked", "clarify")
        assert not (await basket(client, other))["items"]
        await no_orders(client, other)


@pytest.mark.parametrize("prompt", [
    "I have no reaction to peanuts",
    "Can peanuts cause a rash?",
    "If I have no reaction to dairy but have a serious reaction to peanuts",
    "My friend has no reaction to dairy but has a serious reaction to peanuts, but they are not eating this order",
    "Do I have no reaction to dairy but have a bad reaction to peanuts?",
])
@pytest.mark.asyncio
async def test_inquiry_and_declared_absence_never_create_or_clear_policy(client, prompt):
    fresh, _ = web_user()
    saved, _ = web_user(allergens=["peanut"])
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, fresh)
        await chat(client, fresh, prompt)
        assert not rules(fresh)
        assert (await basket(client, fresh))["revision"] == before["revision"]
        # A denial is never an instruction to remove saved restrictions.
        before_saved = await basket(client, saved)
        await chat(client, saved, prompt)
        assert not rules(saved)
        assert (await basket(client, saved))["revision"] == before_saved["revision"]
        blocked = await add(client, saved, "D0010")
        assert blocked.status_code == 409 and blocked.json()["code"] == "ALLERGEN"
        await no_orders(client, fresh)
        await no_orders(client, saved)
