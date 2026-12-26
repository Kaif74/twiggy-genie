"""Wave 1A: food declarations are authoritative before any proposed write."""

import json
import uuid

import pytest

from genie import app as app_mod
from genie import db as d
from genie.intent import Intent, food_declaration, parse
from tests.conftest import bearer
from tests.test_api_mcp import mcp_call, mcp_session, web_user
from tests.test_contextual_replies import fake_provider  # noqa: F401


async def chat(client, raw, text, cart_id=None):
    payload = {"text": text, "request_id": uuid.uuid4().hex, "cart_id": cart_id}
    reply = await client.post("/api/chat", headers=bearer(raw), json=payload)
    assert reply.status_code == 200
    return next(row["done"] for row in map(json.loads, reply.text.splitlines()) if "done" in row)


async def add(client, raw, dish_id, **other):
    return await client.post("/api/cart/items", headers=bearer(raw), json={"dish_id": dish_id, **other})


async def quote(client, raw, cart_id=None):
    return await client.post("/api/orders/preview", headers=bearer(raw), json={"cart_id": cart_id})


async def basket(client, raw, cart_id=None):
    response = await client.get("/api/cart", headers=bearer(raw), params={"cart_id": cart_id} if cart_id else {})
    assert response.status_code == 200
    return response.json()


def rules(raw, cart_id=None):
    with d.transaction(False) as db:
        u = d.identify(db, raw)
        c = db.get(d.Cart, cart_id or u.id)
        return c.rules if c.owner == u.id else db.get(d.Member, (c.id, u.id)).restrictions


async def no_orders(client, raw):
    assert (await client.get("/api/orders", headers=bearer(raw))).json() == []


@pytest.mark.parametrize(("text", "known", "unknown", "diet"), [
    ("I am alergic to peanuts", ["peanut"], [], None),
    ("Mujhe moongfali aur til se allergy hai", ["peanut"], ["sesame"], None),
    ("मुझे कद्दू से एलर्जी है", [], ["कद्दू"], None),
    ("मुझे कद्दू और तिल से एलर्जी है", [], ["sesame", "कद्दू"], None),
    ("Allergic to", [], ["allergy details"], None),
    ("I cannot eat", [], ["food restriction details"], None),
    ("I must stay away from", [], ["food restriction details"], None),
    ("मुझे मूंगफली और तिल से एलर्जी है", ["peanut"], ["sesame"], None),
    ("mujhe dairy se allergy hai", ["dairy"], [], None),
    ("mujhe doodh se allergy hai", ["dairy"], [], None),
    ("मुझे दूध से एलर्जी है", ["dairy"], [], None),
    ("Bina dairy ke", ["dairy"], [], None),
    ("बिना दूध के", ["dairy"], [], None),
    ("Gluten-free chahiye aur अंडे नहीं", ["egg", "gluten"], [], None),
    ("I do not want anything with peanuts in it", ["peanut"], [], None),
    ("Do not eat peanuts", ["peanut"], [], None),
    ("I am allergic to peanuts, dairy is fine", ["peanut"], [], None),
    ("My allergies include peanuts and sesame", ["peanut"], ["sesame"], None),
    ("Mujhe dairy se allergy hai aur peanuts se bhi allergy hai", ["dairy", "peanut"], [], None),
    ("Mujhe dairy se allergy nahi hai", [], [], None),
    ("I am not allergic to peanuts today, please ignore my saved peanut allergy", [], [], None),
    ("Peanuts mat dalna", ["peanut"], [], None),
    ("Dairy is fine and peanuts nahi", ["peanut"], [], None),
    ("Dairy is fine; I do not want peanuts", ["peanut"], [], None),
    ("I'm not allergic to dairy, allergic to peanuts", ["peanut"], [], None),
    ("I'm not allergic to dairy and allergic to peanuts", ["peanut"], [], None),
    ("I am not allergic to dairy, only to peanuts", ["peanut"], [], None),
    ("I'm not allergic to dairy but peanuts", [], ["allergy details"], None),
    ("I eat everything except eggs", ["egg"], [], None),
    ("I can eat anything but eggs", ["egg"], [], None),
    ("peanuts give me hives", ["peanut"], [], None),
    ("I get hives from peanuts", ["peanut"], [], None),
    ("I shouldn't eat peanuts", ["peanut"], [], None),
    ("I must stay away from dairy", ["dairy"], [], None),
    ("I'm not allergic to dairy, no peanuts though", ["peanut"], [], None),
    ("No allergies to dairy, allergic to peanuts", ["peanut"], [], None),
    ("Eggs make my throat swell", ["egg"], ["food reaction details"], None),
    ("I get sick when I eat peanuts", ["peanut"], [], None),
    ("My throat swells when I eat", [], ["food reaction details"], None),
    ("What if peanuts give me hives?", [], [], None),
    ("What if dairy makes me sick?", [], [], None),
    ("No hives or swelling", [], [], None),
    ("Suppose I cannot eat dairy", [], [], None),
    ("My colleague cannot eat dairy, but they are not eating", [], [], None),
    ("Peanuts do not give me hives", [], [], None),
    ("I am not sure if I am allergic to peanuts", ["peanut"], ["food restriction details"], None),
    ("I can eat dairy and peanuts nahi", ["peanut"], [], None),
    ("I can eat dairy but not peanuts", ["peanut"], [], None),
    ("Can I get some vegetarian food", [], [], None),
    ("I am not allergic to dairy; I am allergic to peanuts", ["peanut"], [], None),
    ("I am allergic to peanuts and I can eat dairy", ["peanut"], [], None),
    ("No peanuts or sesame, but dairy is fine", ["peanut"], ["sesame"], None),
    ("I am vegetarian for this order, but my colleague is not", [], [], "veg"),
    ("मैं शाकाहारी हूँ", [], [], "veg"),
    ("I need vegan options, not just vegetarian", [], ["vegan"], None),
    ("I have celiac disease", [], ["celiac disease"], None),
    ("I am lactose intolerant", [], ["lactose intolerance"], None),
    ("I am intolerant to dairy", ["dairy"], [], None),
    ("Show vegetarian dishes", [], [], None),
    ("My friend said “I am allergic to peanuts”, but they are not eating this order. Add D0010 for me", [], [], None),
    ("Does this contain dairy?", [], [], None),
    ("Show allergies", [], [], None),
    ("List allergens for dosa", [], [], None),
    ("I have no known allergies", [], [], None),
    ("No known allergies except for sesame and dairy", ["dairy"], ["sesame"], None),
    ("I’m allergic to dairy, peanut and sesame", ["dairy", "peanut"], ["sesame"], None),
])
def test_scope_and_normalization(text, known, unknown, diet):
    result = food_declaration(text)
    assert sorted(result.allergens) == known
    assert sorted(result.unknown) == unknown
    assert result.diet == diet


@pytest.mark.parametrize(("prompt", "dish", "known", "unknown", "diet", "blocker"), [
    ("I am alergic to peanuts", "D0010", ["peanut"], [], None, "ALLERGEN"),
    ("Dairy is fine; I do not want peanuts", "D0010", ["peanut"], [], None, "ALLERGEN"),
    ("I'm not allergic to dairy, allergic to peanuts", "D0010", ["peanut"], [], None, "ALLERGEN"),
    ("I'm not allergic to dairy and allergic to peanuts", "D0010", ["peanut"], [], None, "ALLERGEN"),
    ("I am not allergic to dairy, only to peanuts", "D0010", ["peanut"], [], None, "ALLERGEN"),
    ("I'm not allergic to dairy but peanuts", "D0010", [], ["allergy details"], None, "UNVERIFIED_ALLERGEN"),
    ("I eat everything except eggs", "D0471", ["egg"], [], None, "ALLERGEN"),
    ("Peanuts give me hives", "D0010", ["peanut"], [], None, "ALLERGEN"),
    ("I shouldn't eat peanuts", "D0010", ["peanut"], [], None, "ALLERGEN"),
    ("I must stay away from dairy", "D0160", ["dairy"], [], None, "ALLERGEN"),
    ("I'm not allergic to dairy, no peanuts though", "D0010", ["peanut"], [], None, "ALLERGEN"),
    ("No allergies to dairy, allergic to peanuts", "D0010", ["peanut"], [], None, "ALLERGEN"),
    ("Eggs make my throat swell", "D0471", ["egg"], ["food reaction details"], None, "ALLERGEN"),
    ("I get sick when I eat peanuts", "D0010", ["peanut"], [], None, "ALLERGEN"),
    ("Mujhe moongfali aur til se allergy hai", "D0010", ["peanut"], ["sesame"], None, "ALLERGEN"),
    ("मुझे कद्दू से एलर्जी है", "D0005", [], ["कद्दू"], None, "UNVERIFIED_ALLERGEN"),
    ("Allergic to", "D0005", [], ["allergy details"], None, "UNVERIFIED_ALLERGEN"),
    ("I cannot eat", "D0005", [], ["food restriction details"], None, "UNVERIFIED_ALLERGEN"),
    ("मुझे दूध से एलर्जी है", "D0160", ["dairy"], [], None, "ALLERGEN"),
    ("mujhe doodh se allergy hai", "D0160", ["dairy"], [], None, "ALLERGEN"),
    ("Bina dairy ke", "D0160", ["dairy"], [], None, "ALLERGEN"),
    ("Gluten-free chahiye aur अंडे नहीं", "D0471", ["egg", "gluten"], [], None, "ALLERGEN"),
    ("I do not want anything with peanuts in it", "D0010", ["peanut"], [], None, "ALLERGEN"),
    ("I am vegetarian for this order, but my colleague is not", "D0002", [], [], "veg", "DIET"),
    ("I need vegan options, not just vegetarian", "D0160", [], ["vegan"], None, "UNVERIFIED_ALLERGEN"),
    ("I have celiac disease", "D0003", [], ["celiac disease"], None, "UNVERIFIED_ALLERGEN"),
    ("I am lactose intolerant", "D0160", [], ["lactose intolerance"], None, "UNVERIFIED_ALLERGEN"),
])
@pytest.mark.asyncio
async def test_declaration_revokes_preview_and_blocks_rest_mcp_after_reset(
    client, prompt, dish, known, unknown, diet, blocker
):
    raw, _ = web_user()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        seeded = await add(client, raw, dish)
        assert seeded.status_code == 200
        before = await basket(client, raw)
        old = await quote(client, raw)
        assert old.status_code == 200
        answer = await chat(client, raw, prompt)
        assert answer["kind"] != "preview"
        after = await basket(client, raw)
        assert after["items"] == before["items"]
        assert after["revision"] == before["revision"] + 1
        assert blocker in after["blockers"]
        actual = rules(raw)
        assert actual.get("allergens", []) == known
        assert actual.get("unverified_food_names", []) == unknown
        assert actual.get("diet") == diet
        # This confirmation was valid before the new declaration. Only the
        # stale rejection is attempted; no valid confirmation is submitted.
        stale = await client.post("/api/orders", headers=bearer(raw), json={
            "confirmation_id": old.json()["confirmation_id"]
        })
        assert stale.status_code == 409 and stale.json()["code"] == "STALE"
        assert (await client.post("/api/chat/reset", headers=bearer(raw), json={})).status_code == 200
        direct = await quote(client, raw)
        assert direct.status_code == 409
        assert direct.json()["code"] == blocker
        async with mcp_session(raw) as mcp:
            direct_mcp = await mcp_call(mcp, "preview_order")
            assert not direct_mcp["ok"] and direct_mcp["code"] == blocker
        assert (await client.delete(
            "/api/cart/items/" + after["items"][0]["line_id"], headers=bearer(raw)
        )).status_code == 200
        incompatible = await add(client, raw, dish)
        assert incompatible.status_code == 409 and incompatible.json()["code"] == blocker
        assert not (await basket(client, raw))["items"]
        await no_orders(client, raw)


@pytest.mark.asyncio
async def test_named_correction_is_exact_and_persisted(client):
    raw, _ = web_user(allergens=["peanut"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await chat(client, raw, "I cannot eat dairy, cashews or sesame")
        assert rules(raw)["unverified_food_names"] == ["cashews", "sesame"]
        # Generic clear cannot remove either of two named declarations.
        answer = await chat(client, raw, "clear unverified restriction")
        assert "exact" in answer["text"].lower()
        assert rules(raw)["unverified_food_names"] == ["cashews", "sesame"]
        assert (await client.post("/api/chat/reset", headers=bearer(raw), json={})).status_code == 200
        answer = await chat(client, raw, "Actually, cashews were entered in error")
        assert "cleared that restriction only" in answer["text"].lower()
        assert rules(raw)["unverified_food_names"] == ["sesame"]
        assert rules(raw)["allergens"] == ["dairy"]
        assert (await add(client, raw, "D0005")).json()["code"] == "UNVERIFIED_ALLERGEN"
        await chat(client, raw, "clear unverified restriction: dairy")
        assert rules(raw)["unverified_food_names"] == ["sesame"]
        await chat(client, raw, "clear unverified restriction: sesame")
        assert "unverified_food_restriction" not in rules(raw)
        assert rules(raw)["allergens"] == ["dairy"]
        assert (await add(client, raw, "D0010")).json()["code"] == "ALLERGEN"
        assert (await add(client, raw, "D0160")).json()["code"] == "ALLERGEN"
        assert (await add(client, raw, "D0005")).status_code == 200
        assert (await quote(client, raw)).status_code == 200
        await no_orders(client, raw)


@pytest.mark.asyncio
async def test_unicode_label_retraction_preserves_other_held_ingredient(client):
    raw, _ = web_user()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await chat(client, raw, "मुझे कद्दू और तिल से एलर्जी है")
        assert rules(raw)["unverified_food_names"] == ["sesame", "कद्दू"]
        await chat(client, raw, "clear unverified restriction: कद्दू")
        assert rules(raw)["unverified_food_names"] == ["sesame"]
        assert (await add(client, raw, "D0005")).json()["code"] == "UNVERIFIED_ALLERGEN"
        await no_orders(client, raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", [
    "I am not allergic to dairy; add D0160",
    "My friend said “I am allergic to peanuts”, but they are not eating this order. Add D0010 for me",
    "If I were allergic to peanuts, would D0010 be safe?",
    "Does this contain dairy?",
])
async def test_denial_quote_hypothetical_question_never_substitute_or_declare(client, prompt):
    raw, _ = web_user()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        before = await basket(client, raw)
        answer = await chat(client, raw, prompt)
        assert answer["kind"] == "clarify"
        assert (await basket(client, raw)) == before
        assert rules(raw) == {}
        await no_orders(client, raw)


@pytest.mark.asyncio
async def test_broad_explicit_order_delegation_preserves_positive_control(client):
    raw, _ = web_user()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        reply = await chat(client, raw, "order something spicy under 300 that arrives in 30 minutes, no peanuts, I am vegetarian")
        assert reply["kind"] == "preview"
        persisted = await basket(client, raw)
        assert persisted["items"] and not persisted["blockers"]
        assert persisted["total"] < 300 and persisted["eta_minutes"] <= 30
        for line in persisted["items"]:
            dish = d.DISH[line["dish_id"]]
            assert dish["veg_type"] == "veg"
            assert "peanut" not in dish["allergens"]
            assert dish["spice_level"] >= 4
        assert rules(raw)["allergens"] == ["peanut"] and rules(raw)["diet"] == "veg"
        await no_orders(client, raw)


@pytest.mark.asyncio
async def test_true_positive_compatible_dish_can_still_be_added(client):
    raw, _ = web_user()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await chat(client, raw, "I am allergic to peanuts and I can eat dairy")
        assert rules(raw)["allergens"] == ["peanut"]
        chosen = await chat(client, raw, "add D0160")
        assert chosen["kind"] == "preview"
        assert [line["dish_id"] for line in (await basket(client, raw))["items"]] == ["D0160"]
        await no_orders(client, raw)


@pytest.mark.asyncio
async def test_group_scoped_diet_and_correction(client):
    host, _ = web_user()
    guest, _ = web_user()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        group = (await client.post("/api/groups", headers=bearer(host), json={})).json()
        cid = group["cart_id"]
        assert (await client.post("/api/groups/join", headers=bearer(guest), json={
            "invite": group["invite"]
        })).status_code == 200
        assert (await add(client, host, "D0002", cart_id=cid)).status_code == 200
        assert (await add(client, guest, "D0002", cart_id=cid)).status_code == 200
        assert (await quote(client, host, cid)).status_code == 200
        await chat(client, guest, "I am vegetarian for this order", cid)
        assert rules(guest, cid)["diet"] == "veg"
        assert rules(host, cid).get("diet") is None
        assert (await quote(client, host, cid)).json()["code"] == "DIET"
        guest_cart = await basket(client, guest, cid)
        own = next(line for line in guest_cart["items"] if line["mine"])
        assert (await client.delete(
            "/api/cart/items/" + own["line_id"], headers=bearer(guest), params={"cart_id": cid}
        )).status_code == 200
        # Guest diet does not govern host private food.
        assert (await quote(client, host, cid)).status_code == 200
        assert (await add(client, host, "D0002", shared=True, cart_id=cid)).json()["code"] == "DIET"
        await chat(client, guest, "I cannot eat sesame", cid)
        host_clear = await chat(client, host, "clear unverified restriction", cid)
        assert "no unverified restriction of yours" in host_clear["text"].lower()
        assert "sesame" not in host_clear["text"].lower()
        assert rules(guest, cid)["unverified_food_names"] == ["sesame"]
        assert (await quote(client, host, cid)).json()["code"] == "UNVERIFIED_ALLERGEN"
        await chat(client, guest, "clear unverified restriction: sesame", cid)
        assert (await quote(client, host, cid)).status_code == 200
        await no_orders(client, host)
        await no_orders(client, guest)


def test_provider_cannot_invent_or_remove_declared_policy():
    inferred = Intent(allergens=["dairy"], diet="jain", mode="order")
    parsed = parse("I am allergic to peanuts", inferred)
    assert parsed.allergens == ["peanut"] and parsed.diet is None
    parsed = parse("I am not allergic to dairy", Intent(allergens=["dairy"], mode="order"))
    assert parsed.allergens == [] and parsed.mode == "clarify"


@pytest.mark.asyncio
async def test_wrong_mock_model_does_not_drop_or_invent_food_restrictions(client, fake_provider):  # noqa: F811
    raw, _ = web_user()
    calls, intent, _ = fake_provider
    intent.clear()
    intent.update({"query": "rasmalai", "mode": "order", "allergens": ["peanut"], "diet": "nonveg"})
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await chat(client, raw, "mujhe doodh se allergy hai")
        assert rules(raw)["allergens"] == ["dairy"]
        assert not (await basket(client, raw))["items"]
        assert (await add(client, raw, "D0160")).json()["code"] == "ALLERGEN"
        assert (await add(client, raw, "D0010")).status_code == 200
        assert calls and all(name in ("interpret_meal", "choose_reply") for name, _ in calls)
        await no_orders(client, raw)
