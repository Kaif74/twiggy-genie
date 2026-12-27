"""Ordinary conversation and a distinct browse are not durable food holds."""
from uuid import uuid4

import pytest

from genie import app as a
from genie import db as d
from genie.intent import food_declaration
from tests.conftest import bearer
from tests.test_api_mcp import mcp_call, mcp_session, web_user
from tests.test_cart_reference_rollout import chat, read_only
from tests.test_contextual_replies import fake_provider  # noqa: F401
from tests.test_food_declarations import add, basket, no_orders, quote, rules
from tests.test_smoke_memory_fixes import no_network_or_orders  # noqa: F401
from tests.test_visible_chat_scope import snapshot

MODES = ["off", "verified", "full"]
REFUSALS = [
    "no change", "no changes", "no change please", "No, no change",
    "No changes needed", "no change in budget", "No changes to my cart",
    "No change to my saved preferences", "No modifications", "No adjustments needed",
    "No updates", "No other changes", "No filter changes", "No other filters",
    "No more", "No more items", "No extra items", "No new items",
    "No need now", "No, nothing", "No, nothing else",
    "No, keep it", "No, keep the same cart", "No, just keep what I have",
    "No change karo", "No change mat karo", "No change nahi",
    "No, kuch nahi", "No, koi change nahi", "No, abhi nahi",
    "No बदलाव", "No, बस", "Nothing", "No thanks", "Not now",
    "Kuch nahi", "कोई बदलाव नहीं",
    "No change, just add D2716", "No change, bas add D2716",
]

BROWSE = [
    ("No peanuts, any Chinese under ₹500", "Chinese", "peanut"),
    ("No peanuts, some Chinese food under 500", "Chinese", "peanut"),
    ("No peanuts, Chinese dishes under 500", "Chinese", "peanut"),
    ("Avoid dairy, any desserts under ₹500", "Desserts", "dairy"),
    ("No peanuts, kuch Chinese dikhao", "Chinese", "peanut"),
    ("No peanuts, any Chinese", "Chinese", "peanut"),
    ("No peanuts, some North Indian food under 500", "North Indian", "peanut"),
    ("No peanuts aur Chinese food under 500", "Chinese", "peanut"),
    ("No dairy, कोई चाइनीज खाना ५०० से कम", "Chinese", "dairy"),
    ("I am allergic to peanuts, any Chinese under 500", "Chinese", "peanut"),
    ("No peanuts, any Chinese under500", "Chinese", "peanut"),
    ("No peanuts, any Chinese under₹500", "Chinese", "peanut"),
    ("No peanuts, any Chinese less than 500", "Chinese", "peanut"),
    ("No peanuts, any Chinese 500se kam", "Chinese", "peanut"),
]

GENUINE = [
    ("No change and no peanuts", ["peanut"], []),
    ("No change, I am allergic to sesame", [], ["sesame"]),
    ("No change, mujhe doodh se allergy hai", ["dairy"], []),
    ("No change aur til mat dalna", [], ["sesame"]),
    ("No change, just add D2716, I am allergic to sesame", [], ["sesame"]),
    ("No peanuts, any Chinese under 500 and no sesame", ["peanut"], ["sesame"]),
    ("Avoid dairy, any desserts under 500, no gluten", ["dairy", "gluten"], []),
    ("No peanuts, any Chinese under 500, I am allergic to sesame", ["peanut"], ["sesame"]),
    ("No peanuts, any Chinese under 500, sesame allergy", ["peanut"], ["sesame"]),
    ("No peanuts, any sesame", ["peanut"], ["sesame"]),
    ("No peanuts and sesame", ["peanut"], ["sesame"]),
    ("No peanuts, any Chinese cabbage under 500", ["peanut"], ["chinese cabbage"]),
    ("No peanuts, any sesame chicken under 500", ["peanut"], ["sesame chicken"]),
    ("No peanuts and Chinese dishes", ["peanut"], ["chinese"]),
    ("I am allergic to peanuts, Chinese food", ["peanut"], ["chinese"]),
    ("I am allergic to peanuts and Chinese food under 500", ["peanut"], ["chinese"]),
    ("I am allergic to Chinese food", [], ["chinese"]),
    ("No peanuts, Chinese food doesn't suit me", ["peanut"], ["chinese"]),
    ("I am allergic to change", [], ["change"]),
    ("No change and sesame", [], ["change", "sesame"]),
    ("No more sugar", [], ["more sugar"]),
    ("No peanuts, Chinese food", ["peanut"], ["chinese"]),
    ("No peanuts, Chinese dishes", ["peanut"], ["chinese"]),
    ("I can't eat dairy, no peanuts, any Chinese under 500", ["dairy", "peanut"], []),
    ("No changes to the diet, no sesame", [], ["sesame"]),
    ("I am allergic to peanuts, any Chinese food", ["peanut"], ["chinese"]),
    ("I am allergic to peanuts and any Chinese under 500", ["peanut"], ["chinese"]),
    ("I am allergic to peanuts, Chinese food under 500", ["peanut"], ["chinese"]),
    ("No peanuts, any Chinese cabbage under500", ["peanut"], ["chinese cabbage"]),
    ("No peanuts, any Chinese under500 and no sesame", ["peanut"], ["sesame"]),
]


@pytest.mark.parametrize("text", REFUSALS)
def test_exact_nonfood_refusals(text):
    declaration = food_declaration(text)
    assert not declaration.allergens and not declaration.unknown and not declaration.diet


@pytest.mark.parametrize("text, cuisine, known", BROWSE)
def test_explicit_positive_browse_does_not_join_avoidance_list(text, cuisine, known):
    declaration = food_declaration(text)
    assert declaration.allergens == {known} and not declaration.unknown


@pytest.mark.parametrize("text, known, unknown", GENUINE)
def test_real_and_ambiguous_food_declarations_still_fail_closed(text, known, unknown):
    declaration = food_declaration(text)
    assert declaration.allergens == set(known)
    assert declaration.unknown == set(unknown)


def runtime_mode(monkeypatch, provider_fixture, flag, **intent):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", flag)
    if flag == "off":
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    _, proposal, _ = provider_fixture
    proposal.update(intent)


def actor():
    raw, _ = web_user(city="Bengaluru", budget=1500, diet="veg")
    with d.transaction(False) as db:
        return raw, d.identify(db, raw).id


async def set_cap(client, raw):
    response = await client.post(
        "/api/cart/items", headers=bearer(raw),
        json={"operation": "restrict", "constraints": {"max_total": 1000}},
    )
    assert response.status_code == 200 and response.json()["ok"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("text", [
    "No change", "No changes", "No change in budget", "No, nothing else",
    "No more", "No filter changes", "No, keep the same cart",
    "No change karo", "No, kuch nahi", "No, कोई बदलाव नहीं",
    "Nothing", "No thanks", "Not now",
])
async def test_refusal_keeps_cart_policy_and_fresh_preview(
    client, monkeypatch, fake_provider, no_network_or_orders, mode, text,  # noqa: F811
):
    runtime_mode(monkeypatch, fake_provider, mode, mode="order", query="Mysore Masala Dosa", quantity=9)
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        assert (await add(client, raw, "D0001")).status_code == 200
        await set_cap(client, raw)
        await chat(client, raw, "I am allergic to dairy", view)
        before = await basket(client, raw)
        original = rules(raw).copy()
        assert (await quote(client, raw)).status_code == 200
        answer = await chat(client, raw, text, view)
        read_only(answer)
        after = await basket(client, raw)
        assert after["items"] == before["items"] and after["revision"] == before["revision"]
        assert rules(raw) == original and not after["blockers"]
        assert not snapshot(uid, view)["chat"].get("unverified_restrictions")
        assert (await client.post("/api/chat/reset", headers=bearer(raw), json={"view_id": view})).status_code == 200
        assert (await quote(client, raw)).status_code == 200
        async with mcp_session(raw) as session:
            assert (await mcp_call(session, "preview_order"))["ok"]
        await no_orders(client, raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("text, cuisine, known", BROWSE)
async def test_mixed_positive_browse_preserves_genuine_policy(
    client, monkeypatch, fake_provider, no_network_or_orders, mode, text, cuisine, known,  # noqa: F811
):
    runtime_mode(monkeypatch, fake_provider, mode, mode="search", cuisine=cuisine, query="", quantity=1)
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        assert (await add(client, raw, "D0001")).status_code == 200
        await set_cap(client, raw)
        await chat(client, raw, "I am allergic to dairy", view)
        before = await basket(client, raw)
        answer = await chat(client, raw, text, view)
        read_only(answer)
        after = await basket(client, raw)
        policy = rules(raw)
        assert set(policy["allergens"]) == {"dairy", known}
        assert policy["max_total"] == 1000 and not policy.get("unverified_food_restriction")
        assert not policy.get("unverified_food_names") and not after["blockers"]
        assert before["items"] == after["items"] and before["budget"] == after["budget"]
        assert not snapshot(uid, view)["chat"].get("unverified_restrictions")
        # A safe clarification is allowed if the multilingual browse cannot
        # ground the topic; a fresh explicit read must remain usable.
        if answer["kind"] != "options":
            assert answer["kind"] in ("clarify", "no_match"), answer
            answer = await chat(client, raw, f"show {cuisine} under 500", view)
        assert answer["kind"] == "options" and answer["options"], answer
        for row in answer["options"]:
            dish = d.DISH[row["id"]]
            assert d.REST[dish["restaurant_id"]]["cuisine"] == cuisine
            assert not {"dairy", known}.intersection(dish["allergens"])
            if "500" in text or "५००" in text:
                assert dish["price"] < 500
        assert (await basket(client, raw))["items"] == before["items"]
        assert (await quote(client, raw)).status_code == 200
        await no_orders(client, raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("text, known, unknown", [
    ("No change and no peanuts", ["peanut"], []),
    ("No change, I am allergic to sesame", [], ["sesame"]),
    ("No change, mujhe doodh se allergy hai", ["dairy"], []),
    ("No change aur til mat dalna", [], ["sesame"]),
    ("No peanuts, any Chinese under 500 and no sesame", ["peanut"], ["sesame"]),
    ("No peanuts, any sesame", ["peanut"], ["sesame"]),
    ("No peanuts, any Chinese cabbage under 500", ["peanut"], ["chinese cabbage"]),
    ("I am allergic to peanuts and Chinese food under 500", ["peanut"], ["chinese"]),
    ("I am allergic to Chinese food", [], ["chinese"]),
    ("I am allergic to change", [], ["change"]),
])
async def test_genuine_restrictions_survive_and_cannot_be_cleared_by_refusal(
    client, monkeypatch, fake_provider, no_network_or_orders, mode, text, known, unknown,  # noqa: F811
):
    runtime_mode(monkeypatch, fake_provider, mode, mode="search", cuisine="Chinese", query="", quantity=1)
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        assert (await add(client, raw, "D0001")).status_code == 200
        before = await basket(client, raw)
        await chat(client, raw, text, view)
        policy = rules(raw).copy()
        assert set(policy.get("allergens", [])) == set(known)
        assert set(policy.get("unverified_food_names", [])) == set(unknown)
        after = await basket(client, raw)
        assert after["items"] == before["items"]
        if unknown:
            assert "UNVERIFIED_ALLERGEN" in after["blockers"]
        await chat(client, raw, "No change", view)
        assert rules(raw) == policy
        assert (await basket(client, raw))["revision"] == after["revision"]
        assert (await client.post("/api/chat/reset", headers=bearer(raw), json={"view_id": view})).status_code == 200
        status = 409 if unknown else 200
        assert (await quote(client, raw)).status_code == status
        async with mcp_session(raw) as session:
            assert (await mcp_call(session, "preview_order"))["ok"] == (status == 200)
        assert snapshot(uid, view)["items"]
        await no_orders(client, raw)
