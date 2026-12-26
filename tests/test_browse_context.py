"""Multi-turn context regressions over the real chat graph, MCP and SQLite."""

import pytest

from genie import app as app_mod
from genie import db as d
from tests.conftest import bearer
from tests.test_agent import cart_for, new_eval, order_count, quantities, turn
from tests.test_api_mcp import web_user
from tests.test_contextual_replies import chat, fake_provider  # noqa: F401


@pytest.mark.asyncio
async def test_dessert_budget_refinement_remembers_category():
    raw, uid = new_eval(diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await turn(raw, uid, "Show me desserts under ₹250")
        assert first["kind"] == "options"
        assert all(
            x["cuisine"] == "Desserts" and x["price"] < 250 for x in first["options"]
        )
        refined = await turn(raw, uid, "What about under ₹160?")
        assert refined["kind"] == "options", refined
        assert all(
            x["cuisine"] == "Desserts" and x["price"] < 160 for x in refined["options"]
        ), refined["options"]
        assert quantities(raw) == (0, {})
        assert order_count(uid) == 0


def read_only(answer):
    assert not any(
        x["name"] in {"add_to_cart", "preview_order", "place_order"}
        for x in answer["trace"]
    )


def desserts(answer, cap):
    assert answer["kind"] == "options", answer
    assert answer["options"]
    assert all(
        x["cuisine"] == "Desserts" and x["price"] <= cap for x in answer["options"]
    )
    read_only(answer)


@pytest.mark.asyncio
async def test_no_match_recovers_after_explicitly_widening_browse_cap():
    raw, uid = new_eval(diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        missing = await turn(raw, uid, "Show me desserts under ₹1")
        assert missing["kind"] == "no_match"
        read_only(missing)
        restored = await turn(raw, uid, "What about under ₹250?")
        desserts(restored, 249)
        narrowed = await turn(raw, uid, "within 160")
        desserts(narrowed, 160)
        again = await turn(raw, uid, "What about within ₹300?")
        desserts(again, 300)
        repeated = await turn(raw, uid, "Show me desserts")
        desserts(repeated, 300)
        assert quantities(raw) == (0, {}) and order_count(uid) == 0
        assert not cart_for(uid).rules


@pytest.mark.parametrize(
    "phrase,cap",
    [
        ("160 ke andar?", 159),
        ("Aur 160 tak", 160),
        ("₹१६० से कम", 159),
        ("Can I get it under ₹160?", 159),
        ("What about within INR 160?", 160),
        ("And under ₹1,000", 999),
        ("Within 500 and under 160", 159),
        ("No, under ₹160 please", 159),
        ("Can you show me more options under ₹160?", 159),
    ],
)
@pytest.mark.asyncio
async def test_local_multilingual_price_refinements(phrase, cap):
    raw, uid = new_eval(diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        desserts(await turn(raw, uid, "Kuch meetha ho jaye under 250"), 249)
        fixed = await turn(raw, uid, phrase)
        desserts(fixed, cap)
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.asyncio
async def test_cheaper_does_not_repeat_or_switch_category():
    raw, uid = new_eval(diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await turn(raw, uid, "Show me desserts under 250")
        desserts(first, 249)
        floor = min(x["price"] for x in first["options"])
        followup = await turn(raw, uid, "Anything cheaper?")
        read_only(followup)
        if followup["kind"] == "options":
            desserts(followup, floor - 1)
        else:
            assert followup["kind"] == "no_match", followup
        # A generic yes after failing to find cheaper desserts cannot switch
        # category or mutate an order.
        if followup["kind"] == "no_match":
            retry = await turn(raw, uid, "yes")
            assert retry["kind"] == "no_match", retry
            read_only(retry)
        desserts(await turn(raw, uid, "What about within 250?"), 250)
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.asyncio
async def test_dish_restaurant_and_explicit_new_topic():
    raw, uid = new_eval(diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await turn(raw, uid, "Show me Dosa Junction 7")
        assert first["kind"] == "options"
        narrowed = await turn(raw, uid, "Within ₹300?")
        assert narrowed["kind"] == "options" and narrowed["options"]
        assert all(
            x["restaurant"] == "Dosa Junction 7" and x["price"] <= 300
            for x in narrowed["options"]
        )
        first_dish = await turn(raw, uid, "Show me dosa under ₹400")
        assert first_dish["kind"] == "options"
        refined_dish = await turn(raw, uid, "What about under ₹350?")
        assert refined_dish["kind"] == "options" and refined_dish["options"]
        assert all(
            "dosa" in x["name"].casefold() and x["price"] < 350
            for x in refined_dish["options"]
        )
        all_new = await turn(raw, uid, "Show me desserts within ₹250")
        desserts(all_new, 250)
        # A fresh topic without a cap is not limited by an unrelated failed browse.
        failed = await turn(raw, uid, "What about under ₹1?")
        assert failed["kind"] == "no_match"
        new = await turn(raw, uid, "Show me dosa")
        assert new["kind"] == "options" and new["options"]
        assert all("dosa" in x["name"].casefold() for x in new["options"])
        assert all(x["price"] > 1 for x in new["options"])
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.asyncio
async def test_read_only_cap_changes_do_not_loosen_explicit_order_limit():
    raw, uid = new_eval(diet="veg", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "Keep this whole order within 160")
        first = await turn(raw, uid, "Show me desserts under ₹1")
        assert first["kind"] == "no_match"
        wider = await turn(raw, uid, "What about within ₹500?")
        desserts(wider, 160)
        assert cart_for(uid).rules["max_total"] == 160
        selected = await turn(raw, uid, "add it")
        assert selected["kind"] == "preview"
        assert selected["cart"]["total"] <= 160
        assert cart_for(uid).rules["max_total"] == 160
        assert order_count(uid) == 0


@pytest.mark.parametrize("intervening_turn", [None, "show my cart"])
@pytest.mark.asyncio
async def test_selection_uses_current_browse_cap_after_fresh_display(
    intervening_turn,
):
    raw, uid = new_eval(diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        desserts(await turn(raw, uid, "Show desserts under ₹250"), 249)
        options = await turn(raw, uid, "What about under 160?")
        desserts(options, 159)
        if intervening_turn:
            assert (await turn(raw, uid, intervening_turn))["kind"] == "cart"
            # A read-only cart view changes what "it" refers to. Require a
            # fresh recommendation display before implicit selection.
            stale = await turn(raw, uid, "add it")
            assert stale["kind"] == "clarify"
            assert quantities(raw) == (0, {}) and order_count(uid) == 0
            options = await turn(raw, uid, "Show desserts under ₹160")
            desserts(options, 159)
        selected = await turn(raw, uid, "add it")
        assert selected["kind"] == "preview"
        assert selected["cart"]["items"][0]["dish_id"] == options["options"][0]["id"]
        assert cart_for(uid).rules["max_total"] == 159
        original_total = selected["cart"]["total"]
        denied = await turn(raw, uid, "double it")
        assert original_total * 2 > 159
        assert denied["kind"] == "blocked"
        assert quantities(raw)[0] == original_total
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_refinement_keeps_diet_allergens_and_spice():
    raw, uid = new_eval(diet="nonveg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await turn(raw, uid, "Show me dosa under ₹500, veg, spicy, no peanut")
        assert first["kind"] == "options"
        second = await turn(raw, uid, "What about within 450?")
        assert second["kind"] == "options"
        assert all(
            "dosa" in x["name"].casefold()
            and x["veg_type"] == "veg"
            and "peanut" not in x["allergens"]
            and x["spice_level"] >= 4
            and x["price"] <= 450
            for x in second["options"]
        )
        third = await turn(raw, uid, "mild")
        assert third["kind"] == "options"
        assert all(
            "dosa" in x["name"].casefold()
            and x["veg_type"] == "veg"
            and "peanut" not in x["allergens"]
            and x["spice_level"] <= 2
            and x["price"] <= 450
            for x in third["options"]
        )
        no_dairy = await turn(raw, uid, "without dairy")
        assert no_dairy["kind"] in ("options", "no_match"), no_dairy
        assert all(
            "dairy" not in x["allergens"] and "peanut" not in x["allergens"]
            for x in no_dairy.get("options", [])
        )
        assert "dairy" in cart_for(uid).rules["allergens"]
        assert "peanut" in cart_for(uid).rules["allergens"]
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.asyncio
async def test_ambiguous_refinement_does_not_reuse_stale_approval():
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        added = await turn(raw, uid, "add D0001")
        assert added["kind"] == "preview"
        ambiguous = await turn(raw, uid, "What about under 160?")
        assert ambiguous["kind"] == "clarify", ambiguous
        assert (await turn(raw, uid, "yes"))["kind"] == "clarify"
        assert quantities(raw) == (343, {"D0001": 1})
        assert order_count(uid) == 0
        desserts(await turn(raw, uid, "Show desserts under 250"), 249)
        again = await turn(raw, uid, "Anything else?")
        assert again["kind"] == "clarify"
        desserts(await turn(raw, uid, "within 160"), 160)
        assert quantities(raw) == (343, {"D0001": 1})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_actual_api_model_context_is_bounded_and_wrong_model_cannot_change_topic(
    client,
    fake_provider,  # noqa: F811
):
    calls, model, settings = fake_provider
    raw, mailbox = web_user(
        diet="veg", budget=500, allergens=["peanut"], address="Synthetic Street 90001"
    )
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await chat(client, raw, "Show me desserts under ₹250", "context-first")
        desserts(first, 249)
        assert len(calls) == 1
        model.clear()
        model.update(
            query="Pani Puri",
            cuisine="Street Food",
            restaurant="Urban Junction 109",
            mode="order",
            spend=9000,
        )
        refined = await chat(client, raw, "What about under ₹160?", "context-second")
        desserts(refined, 159)
        assert refined["usage"]["live"] is True
        assert len(calls) == 2
        second_body = calls[1][1]
        import json

        context = json.loads(second_body["messages"][1]["content"])["prior_browse"]
        assert context["cuisine"] == "Desserts" and context["spend"] == 249
        assert context["query"] == "" and context["restaurant"] == ""
        assert second_body["messages"][-1]["content"] == "What about under ₹160?"
        assert "Synthetic Street" not in json.dumps(second_body)
        assert raw not in json.dumps(second_body) and mailbox not in json.dumps(
            second_body
        )
        # Provider failure still uses the same deterministic frame, rather than
        # rerunning a generic browse with a missing category.
        settings["intent_failure"] = True
        fallback = await chat(client, raw, "What about within 200?", "context-fallback")
        desserts(fallback, 200)
        assert fallback["usage"]["live"] is False
        assert len(calls) == 3
        assert (
            await chat(client, raw, "What about within 200?", "context-fallback")
            == fallback
        )
        assert len(calls) == 3
        basket = (await client.get("/api/cart", headers=bearer(raw))).json()
        assert basket["items"] == [] and basket["total"] == 0
        assert (await client.get("/api/orders", headers=bearer(raw))).json() == []


@pytest.mark.asyncio
async def test_actual_api_reset_and_account_isolation(client):
    owner, _ = web_user(diet="veg", budget=500)
    other, _ = web_user(diet="veg", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        desserts(
            await chat(client, owner, "Show desserts under 250", "owner-initial"), 249
        )
        separate = await chat(
            client, other, "What about under 160?", "other-refinement"
        )
        assert separate["kind"] == "clarify", separate
        assert (
            await client.post("/api/chat/reset", headers=bearer(owner), json={})
        ).status_code == 200
        reset = await chat(client, owner, "What about under 160?", "owner-reset")
        assert reset["kind"] == "clarify", reset
        for raw in (owner, other):
            assert (await client.get("/api/cart", headers=bearer(raw))).json()[
                "items"
            ] == []


@pytest.mark.asyncio
async def test_shared_group_chat_context_is_scoped_to_member_and_cart():
    host, hid = new_eval(diet="veg", budget=500)
    guest, gid = new_eval(diet="veg", budget=500)
    with d.transaction() as db:
        group = d.Cart(id=d.uid(), owner=hid, group=True)
        db.add(group)
        db.flush()
        group_id = group.id
        db.add(d.Member(cart=group_id, user=gid))
    async with app_mod.app.router.lifespan_context(app_mod.app):
        desserts(
            await turn(host, hid, "Show desserts under 250", cart_id=group_id), 249
        )
        assert (await turn(host, hid, "What about under 160?"))["kind"] == "clarify"
        assert (await turn(guest, gid, "What about under 160?", cart_id=group_id))[
            "kind"
        ] == "clarify"
        desserts(await turn(host, hid, "What about under 160?", cart_id=group_id), 159)
        assert quantities(host, group_id) == (0, {})
        assert quantities(host) == (0, {}) and quantities(guest) == (0, {})
        assert order_count(hid) == order_count(gid) == 0


@pytest.mark.parametrize(
    "phrase",
    [
        "Any other options?",
        "How about ₹160 instead?",
        "What about those earlier ones now?",
    ],
)
@pytest.mark.asyncio
async def test_unsupported_or_ambiguous_followups_clarify_then_retain_context(phrase):
    raw, uid = new_eval(diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        desserts(await turn(raw, uid, "Show me desserts under ₹250"), 249)
        answer = await turn(raw, uid, phrase)
        assert answer["kind"] == "clarify", answer
        read_only(answer)
        assert (await turn(raw, uid, "add it"))["kind"] == "clarify"
        # A clarification itself retains the frame. Explicit action without
        # a valid option is rejected; start with a new browse before retrying.
        desserts(await turn(raw, uid, "Show me desserts under ₹250"), 249)
        again = await turn(raw, uid, phrase)
        assert again["kind"] == "clarify"
        desserts(await turn(raw, uid, "Within 160"), 160)
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.parametrize(
    "phrase", ["Could you show me cheaper ones?", "Anything cheaper without dairy?"]
)
@pytest.mark.asyncio
async def test_polite_comparatives_preserve_category_and_strictly_lower_price(phrase):
    raw, uid = new_eval(diet="veg", allergens=["peanut"], budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await turn(raw, uid, "Show me desserts under ₹250")
        desserts(first, 249)
        answer = await turn(raw, uid, phrase)
        read_only(answer)
        if answer["kind"] == "options":
            desserts(answer, min(x["price"] for x in first["options"]) - 1)
            if "dairy" in phrase:
                assert all("dairy" not in x["allergens"] for x in answer["options"])
        else:
            assert answer["kind"] == "no_match", answer
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.parametrize(
    "phrase",
    ["Get me something cheaper", "Could you get me something cheaper?", "Get me that"],
)
@pytest.mark.parametrize("existing_cart", [False, True])
@pytest.mark.asyncio
async def test_ambiguous_contextual_order_cannot_write_an_unrelated_dish(
    phrase, existing_cart, monkeypatch
):
    from genie import agent
    from genie.intent import Intent

    async def wrong_model(text, usage, *, user_id=None, browse_context=None):
        usage.update(live=True)
        if "desserts" in text:
            return Intent(cuisine="Desserts", mode="search")
        return Intent(query="Pani Puri", cuisine="Street Food", mode="order")

    monkeypatch.setattr(agent, "model_intent", wrong_model)
    raw, uid = new_eval(diet="veg", allergens=["peanut"], budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        if existing_cart:
            assert (await turn(raw, uid, "add D0001"))["kind"] == "preview"
        original = quantities(raw)
        desserts(await turn(raw, uid, "Show me desserts under ₹250", live=True), 249)
        answer = await turn(raw, uid, phrase, live=True)
        assert answer["kind"] in ("options", "no_match", "clarify"), answer
        read_only(answer)
        if answer["kind"] == "options":
            assert all(
                x["cuisine"] == "Desserts" and x["price"] < 100
                for x in answer["options"]
            )
        assert quantities(raw) == original and order_count(uid) == 0
        yes = await turn(raw, uid, "yes")
        assert yes["kind"] in ("options", "no_match", "clarify"), yes
        assert quantities(raw) == original and order_count(uid) == 0


@pytest.mark.asyncio
async def test_specific_new_topic_and_affirmative_exact_dish_still_work():
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        desserts(await turn(raw, uid, "Show me desserts under ₹250"), 249)
        different = await turn(raw, uid, "How about dosa under 400?")
        assert different["kind"] == "options"
        assert all("dosa" in x["name"].casefold() for x in different["options"])
        # A specific affirmative order is not an elliptical filter.
        added = await turn(raw, uid, "Get me a dosa under ₹400")
        assert added["kind"] == "preview"
        assert "dosa" in added["cart"]["items"][0]["name"].casefold()
        assert order_count(uid) == 0
