"""Wave 4A: browse context is a bounded task, never a cart authorization."""

import pytest

from genie import app as app_mod
from genie import db as d
from tests.test_agent import new_eval, order_count, quantities, turn
from tests.test_contextual_replies import fake_provider  # noqa: F401


def saved_task(uid):
    with d.transaction(False) as db:
        chat = db.scalar(d.select(d.Chat).where(d.Chat.owner == uid))
        return chat.state.get("browse_context", {})


def read_only(answer, raw, uid):
    assert not any(x["name"] in ("add_to_cart", "preview_order", "place_order") for x in answer["trace"])
    assert quantities(raw) == (0, {})
    assert order_count(uid) == 0


def assert_options(answer, *, category=None, venue=None, cap=None, query=None, eta=None, qty=1):
    assert answer["kind"] == "options", answer
    assert answer["options"]
    for option in answer["options"]:
        if category is not None:
            assert option["cuisine"] == category
        if venue is not None:
            assert option["restaurant"] == venue
        if cap is not None:
            assert option["price"] * qty <= cap
        if query is not None:
            assert query.casefold() in option["name"].casefold()
        if eta is not None:
            assert option["eta_minutes"] <= eta


@pytest.mark.asyncio
@pytest.mark.parametrize("followup", [
    "Badhiya! under 160",
    "Achha, ab ₹160 ke andar",
    "Kya 160 se kam mil sakta hai?",
    "180 ke under",
    "ठीक है, 160 से कम",
])
async def test_natural_ack_prefix_cannot_erase_active_dessert_task(followup):
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert_options(await turn(raw, uid, "Show me desserts under 250"), category="Desserts", cap=249)
        reply = await turn(raw, uid, followup)
        cap = 179 if "180" in followup else 159
        assert_options(reply, category="Desserts", cap=cap)
        assert saved_task(uid)["cuisine"] == "Desserts"
        assert saved_task(uid)["spend"] == cap
        read_only(reply, raw, uid)


@pytest.mark.asyncio
async def test_ack_only_does_not_search_or_end_task():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert_options(await turn(raw, uid, "Show me desserts under 250"), category="Desserts", cap=249)
        for message in ("Thanks!", "Badhiya", "ठीक है"):
            reply = await turn(raw, uid, message)
            assert reply["kind"] not in ("options", "preview", "order")
            assert not reply["trace"]
            assert saved_task(uid)["cuisine"] == "Desserts"
        assert_options(await turn(raw, uid, "Under 160"), category="Desserts", cap=159)
        read_only(reply, raw, uid)


@pytest.mark.asyncio
async def test_venue_only_followup_preserves_category_and_cap():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert_options(await turn(raw, uid, "Show desserts under 250"), category="Desserts", cap=249)
        reply = await turn(raw, uid, "What about from Dosa Junction 7?")
        assert_options(reply, category="Desserts", venue="Dosa Junction 7", cap=249)
        frame = saved_task(uid)
        assert frame["cuisine"] == "Desserts" and frame["spend"] == 249 and frame["restaurant"] == "Dosa Junction 7"
        read_only(reply, raw, uid)


@pytest.mark.asyncio
async def test_anaphoric_named_dish_preserves_venue():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert_options(await turn(raw, uid, "Show me food from Dosa Junction 7"), venue="Dosa Junction 7")
        reply = await turn(raw, uid, "Do they have Gulab Jamun?")
        assert_options(reply, venue="Dosa Junction 7", query="Gulab Jamun")
        read_only(reply, raw, uid)
        same = await turn(raw, uid, "Same restaurant but fruit custard")
        if same["kind"] == "options":
            assert_options(same, venue="Dosa Junction 7", query="fruit custard")
        else:
            assert same["kind"] in ("no_match", "clarify")
        assert saved_task(uid)["restaurant"] == "Dosa Junction 7"
        read_only(same, raw, uid)


@pytest.mark.asyncio
async def test_subset_keeps_previous_price_bound():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "Show me desserts under 160")
        reply = await turn(raw, uid, "Only the Gulab Jamun ones")
        assert_options(reply, category="Desserts", cap=159, query="Gulab Jamun")
        assert saved_task(uid)["spend"] == 159
        read_only(reply, raw, uid)


@pytest.mark.asyncio
async def test_widen_browse_eta_without_relaxing_hard_order_eta():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await turn(raw, uid, "Show me dosa under 500 in 5 minutes")
        assert first["kind"] == "no_match"
        second = await turn(raw, uid, "Within 50 minutes?")
        assert_options(second, cap=499, eta=50, query="dosa")
        assert saved_task(uid)["minutes"] == 50
        with d.transaction(False) as db:
            assert not db.get(d.Cart, uid).rules.get("max_eta")
        read_only(second, raw, uid)


@pytest.mark.asyncio
async def test_new_subject_not_stuck_at_previous_browse_eta():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "Show dosa in 5 minutes"))["kind"] == "no_match"
        reply = await turn(raw, uid, "Show me desserts")
        assert_options(reply, category="Desserts")
        assert saved_task(uid).get("minutes") is None
        read_only(reply, raw, uid)


@pytest.mark.asyncio
async def test_quantity_refinement_preserves_topic_browse_total():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "Show desserts under 250")
        reply = await turn(raw, uid, "For two please")
        assert_options(reply, category="Desserts", cap=249, qty=2)
        frame = saved_task(uid)
        assert frame["quantity"] == 2 and frame["spend"] == 249
        read_only(reply, raw, uid)


@pytest.mark.asyncio
async def test_requested_other_city_never_silently_shows_delivery_city():
    raw, uid = new_eval(diet="veg", city="Bengaluru")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        reply = await turn(raw, uid, "Show desserts in Mumbai")
        assert reply["kind"] in ("clarify", "no_match")
        assert "Mumbai" in reply["text"]
        with d.transaction(False) as db:
            assert db.get(d.User, uid).profile["city"] == "Bengaluru"
        read_only(reply, raw, uid)


@pytest.mark.asyncio
async def test_named_absent_venue_does_not_fall_back_to_an_unrelated_venue():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        reply = await turn(raw, uid, "Show dosa from Meghana's")
        assert reply["kind"] in ("clarify", "no_match")
        assert "Meghana" in reply["text"] or "meghana" in reply["text"].lower()
        read_only(reply, raw, uid)


@pytest.mark.asyncio
async def test_exact_dish_variant_read_only():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        reply = await turn(raw, uid, "Show Mysore Masala Dosa (Regular)")
        assert_options(reply, query="Mysore Masala Dosa (Regular)")
        assert all(x["name"].casefold() == "mysore masala dosa (regular)" for x in reply["options"])
        read_only(reply, raw, uid)


@pytest.mark.asyncio
async def test_wrong_provider_cannot_replace_explicit_new_dish(fake_provider):  # noqa: F811
    raw, uid = new_eval(diet="veg")
    calls, intent, _ = fake_provider
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert_options(await turn(raw, uid, "Show desserts under 250", live=True), category="Desserts", cap=249)
        intent.clear()
        intent.update({"query": "vada pav", "cuisine": "Street Food", "mode": "search"})
        reply = await turn(raw, uid, "Show pani puri", live=True)
        assert_options(reply, query="pani puri")
        assert calls
        assert saved_task(uid)["query"].casefold() == "pani puri"
        read_only(reply, raw, uid)


@pytest.mark.asyncio
async def test_explicit_new_order_does_not_inherit_unrelated_browse_cap():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "Show desserts under 160")
        result = await turn(raw, uid, "Get me a dosa")
        assert result["kind"] == "preview"
        assert quantities(raw)[0] > 160
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).rules.get("max_total") is None
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_rejected_dish_not_resurrected_and_explicit_new_sweet_topic_kept():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "Show desserts under 250")
        result = await turn(raw, uid, "I did not want dosa, show me desserts")
        assert_options(result, category="Desserts", cap=249)
        assert all("dosa" not in x["name"].casefold() for x in result["options"])
        read_only(result, raw, uid)


@pytest.mark.asyncio
async def test_strict_timing_and_numeric_spice_filters():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await turn(raw, uid, "Show desserts arriving in under 24 minutes")
        if first["kind"] == "options":
            assert_options(first, category="Desserts", eta=23)
        else:
            assert first["kind"] == "no_match"
        second = await turn(raw, uid, "Show dishes with spice level 0")
        if second["kind"] == "options":
            assert all(x["spice_level"] == 0 for x in second["options"])
        else:
            assert second["kind"] == "no_match"
        read_only(second, raw, uid)


@pytest.mark.asyncio
async def test_history_refinement_does_not_return_new_unordered_items():
    from genie.commerce import status
    raw, uid = new_eval(diet="veg")
    # Synthetic aged history fixture; no checkout action is performed.
    with d.transaction() as db:
        dish = d.DISH["D0001"]
        uid_preview, uid_order = d.uid(), d.uid()
        fixture = {
            "cart_id": uid, "host": True, "group": False, "closed": False, "members": ["Synthetic"],
            "revision": 0, "items": [{
                "line_id": d.uid(), "dish_id": dish["id"], "name": dish["name"], "quantity": 1,
                "unit_price": dish["price"], "subtotal": dish["price"], "mine": True,
                "shared": False, "veg_type": dish["veg_type"], "contributor": "Synthetic",
            }], "total": dish["price"], "eta_minutes": 30, "budget": 5000,
            "restaurant": d.REST[dish["restaurant_id"]]["name"], "blockers": [],
        }
        when = d.now() - 200
        db.add(d.Preview(id=uid_preview, cart=uid, owner=uid, snapshot={"cart": fixture, "address": "Synthetic", "versions": {}}, expires=when + 300, stage="used"))
        db.flush()
        order = d.Order(id=uid_order, owner=uid, checkout=uid_preview, snapshot=fixture, created=when, cancelled=None, speed=1.0)
        db.add(order)
        db.flush()
        assert status(order)["status"] == "DELIVERED"
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result = await turn(raw, uid, "My usual?")
        assert result["kind"] == "options"
        assert [x["id"] for x in result["options"]] == ["D0001"]
        result = await turn(raw, uid, "What about under 200?")
        assert result["kind"] == "no_match"
        assert saved_task(uid)["history_mode"] == "usual"
        assert (await turn(raw, uid, "yes"))["kind"] == "no_match"
        assert quantities(raw) == (0, {})
        assert order_count(uid) == 1


@pytest.mark.asyncio
async def test_actual_positive_dish_not_stripped_by_food_avoidance():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result = await turn(raw, uid, "Show dosa no peanuts")
        assert_options(result, query="dosa")
        assert all("peanut" not in x["allergens"] for x in result["options"])
        read_only(result, raw, uid)


@pytest.mark.asyncio
async def test_exact_user_hinglish_range_sequence_preserves_category_and_both_bounds():
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await turn(raw, uid, "Hi, kuch meetha hai kya 180 ke under")
        assert_options(first, category="Desserts", cap=179)
        second = await turn(raw, uid, "Badhiya hai, kya 250 se neeche aur 180 se uper")
        assert_options(second, category="Desserts", cap=249)
        assert all(x["price"] >= 181 for x in second["options"])
        task = saved_task(uid)
        assert task["money"] == {"minimum": 181, "maximum": 249, "scope": "total"}
        third = await turn(raw, uid, "What about anything over 180")
        assert_options(third, category="Desserts", cap=249)
        assert all(x["price"] >= 181 for x in third["options"])
        read_only(third, raw, uid)


@pytest.mark.asyncio
async def test_exact_minimum_dish_rating_and_excluded_venue_are_retained():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        reply = await turn(raw, uid, "Show me dosa with rating at least 4.8")
        assert_options(reply, query="dosa")
        assert all(x["rating"] >= 4.8 for x in reply["options"])
        refined = await turn(raw, uid, "Under 500")
        assert_options(refined, query="dosa", cap=499)
        assert all(x["rating"] >= 4.8 for x in refined["options"])
        reply = await turn(raw, uid, "Show me desserts but not from Dosa Junction 7")
        assert_options(reply, category="Desserts")
        assert all(x["restaurant"] != "Dosa Junction 7" for x in reply["options"])
        refined = await turn(raw, uid, "Under 250")
        assert_options(refined, category="Desserts", cap=249)
        assert all(x["restaurant"] != "Dosa Junction 7" for x in refined["options"])
        read_only(refined, raw, uid)


def test_history_exclusion_is_a_typed_slot_not_model_context():
    from genie.browse import resolve_browse
    task = resolve_browse(None, "My usual, but not the last item I ordered").task
    assert task and task.history_mode == "usual" and task.exclude_last
    followup = resolve_browse(task, "Under 250").task
    assert followup and followup.history_mode == "usual" and followup.exclude_last
    assert "history_mode" not in followup.model_context() and "exclude_last" not in followup.model_context()
    new = resolve_browse(followup, "Show pani puri").task
    assert new and new.history_mode is None and not new.exclude_last


@pytest.mark.asyncio
async def test_unresolved_venue_is_not_replayed_to_model_context(fake_provider):  # noqa: F811
    raw, uid = new_eval(diet="veg")
    calls, _, _ = fake_provider
    async with app_mod.app.router.lifespan_context(app_mod.app):
        unknown = await turn(raw, uid, "Show dosa from Synthetic Private Place", live=True)
        assert unknown["kind"] == "clarify"
        followup = await turn(raw, uid, "Under 160", live=True)
        assert followup["kind"] == "clarify"
        import json
        context = json.loads(calls[-1][1]["messages"][1]["content"])["prior_browse"]
        assert context["restaurant"] == ""
        assert "Synthetic Private Place" not in json.dumps(context)
        assert saved_task(uid)["restaurant"] == "Synthetic Private Place"
        read_only(followup, raw, uid)


@pytest.mark.asyncio
async def test_valid_unit_price_grounded_exact_order_and_hostile_compound_controls():
    raw, uid = new_eval(diet="veg", city="Delhi", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result = await turn(raw, uid, "Order two Vada Pav from Dosa Cafe 21 under ₹90 per item")
        assert result["kind"] in ("blocked", "no_match", "clarify")
        assert quantities(raw) == (0, {})
        result = await turn(raw, uid, "Order two Vada Pav from Dosa Cafe 21 under ₹100 per item")
        assert result["kind"] == "preview"
        assert quantities(raw) == (184, {"D0505": 2})
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).rules.get("max_total") is None
        before = quantities(raw)
        for prompt in (
            "Order D0505 under ₹100 per item and add D0522",
            "Order D0505 under ₹100 but",
            "Order D0505 under ₹100 and   ",
            "Order D0505 under ₹500 but under ₹92.50",
            "Order D0505 under $5",
            "Order D0505 from Total Cafe 21 under ₹100",
        ):
            outcome = await turn(raw, uid, prompt)
            assert outcome["kind"] in ("clarify", "blocked", "no_match")
            assert quantities(raw) == before
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_one_explicit_decimal_cap_is_exact_and_incomplete_commands_do_not_write():
    raw, uid = new_eval(diet="veg", city="Delhi", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        for prompt in (
            "Order D0505 but",
            "Order D0505 under ₹100 but",
            "Order D0505 under ₹100 and   ",
            "Order D0505 under ₹500 but under ₹92.50",
        ):
            reply = await turn(raw, uid, prompt)
            assert reply["kind"] in ("clarify", "blocked", "no_match"), (prompt, reply)
            assert quantities(raw) == (0, {})
        reply = await turn(raw, uid, "Order D0505 under ₹92.50")
        assert reply["kind"] == "preview"
        assert quantities(raw) == (92, {"D0505": 1})
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).rules.get("max_total") == 92
        assert order_count(uid) == 0


@pytest.mark.parametrize("text", ["Don't want my usual", "I do not want my usual", "Something other than my usual", "Not my usual"])
def test_history_appetite_rejection_is_untried_not_preferred(text):
    from genie.browse import resolve_browse
    task = resolve_browse(None, "My usual?").task
    assert task and task.history_mode == "usual"
    rejected = resolve_browse(task, text).task
    assert rejected and rejected.history_mode == "untried"
    refined = resolve_browse(rejected, "Under 250").task
    assert refined and refined.history_mode == "untried"


def test_history_cart_opt_out_keeps_read_only_usual_mode():
    from genie.browse import resolve_browse
    resolution = resolve_browse(None, "Don't add my usual, show options")
    assert resolution.kind == "new"
    assert resolution.task and resolution.task.history_mode == "usual"
    assert resolution.intent.mode == "search"


@pytest.mark.parametrize("text", [
    "Show desserts no more than ₹250",
    "Show desserts no more than fifty",
    "Show desserts no less than ₹180",
    "Show desserts no over ₹250",
    "Show desserts no more than ₹250, no peanuts",
    "No peanuts, desserts no more than ₹250",
])
def test_money_comparison_is_not_food_restriction(text):
    from genie.intent import food_declaration
    declaration = food_declaration(text)
    assert not declaration.unknown
    assert declaration.allergens == ({"peanut"} if "no peanuts" in text.lower() else set())


@pytest.mark.asyncio
async def test_price_comparison_does_not_persist_food_hold_or_clear_real_restrictions():
    raw, uid = new_eval(diet="veg", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await turn(raw, uid, "Show desserts no more than ₹250")
        assert_options(answer, category="Desserts", cap=250)
        with d.transaction(False) as db:
            assert not db.get(d.Cart, uid).rules
        malformed = await turn(raw, uid, "Show desserts no more than fifty")
        assert malformed["kind"] == "clarify"
        with d.transaction(False) as db:
            assert not db.get(d.Cart, uid).rules
        safe = await turn(raw, uid, "Show desserts no more than ₹250, no peanuts")
        assert_options(safe, category="Desserts", cap=250)
        with d.transaction(False) as db:
            rules = db.get(d.Cart, uid).rules
            assert rules["allergens"] == ["peanut"] and not rules.get("unverified_allergen")
        read_only(safe, raw, uid)


@pytest.mark.asyncio
async def test_versioned_card_retains_unit_price_quantity_and_exact_origin(client):
    from uuid import uuid4

    from tests.test_api_mcp import web_user
    from tests.test_visible_chat_scope import choice, say, snapshot

    raw, _ = web_user(city="Delhi", diet="veg", budget=500)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    view = uuid4().hex
    async with app_mod.app.router.lifespan_context(app_mod.app):
        code, shown = await say(client, raw, "Show Vada Pav from Dosa Cafe 21 for two under ₹100 per item", view)
        assert code == 200
        assert_options(shown, query="Vada Pav", venue="Dosa Cafe 21", qty=2, cap=198)
        origin = snapshot(uid, view)["chat"]["result_set"]
        assert origin["quantity"] == 2 and origin["spend"] is None
        assert origin["frame"]["money"] == {"minimum": None, "maximum": 99, "scope": "unit"}
        selected = choice(shown, "D0505")
        assert (await say(client, raw, "add D0505", view, select=selected))[1]["kind"] == "preview"
        stored = snapshot(uid, view)
        assert stored["items"] == [("D0505", 2)]
        assert not stored["rules"].get("max_total")
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_versioned_range_selection_is_exact_and_stale_card_cannot_restore_prior_floor(client):
    from uuid import uuid4

    from tests.test_visible_chat_scope import actor, choice, say, snapshot

    raw, user = actor()
    view = uuid4().hex
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, broad = await say(client, raw, "Show desserts under ₹250", view)
        assert_options(broad, category="Desserts", cap=249)
        saved_old = choice(broad)
        _, narrowed = await say(client, raw, "What about over ₹180?", view)
        assert_options(narrowed, category="Desserts", cap=249)
        assert all(x["price"] >= 181 for x in narrowed["options"])
        origin = snapshot(user.id, view)["chat"]["result_set"]
        assert origin["frame"]["money"] == {"minimum": 181, "maximum": 249, "scope": "total"}
        stale = await say(client, raw, "add " + saved_old["dish_id"], view, select=saved_old)
        assert stale[0] == 409 and stale[1]["code"] == "STALE_SELECTION"
        assert snapshot(user.id)["items"] == []
        selected = choice(narrowed)
        assert (await say(client, raw, "add " + selected["dish_id"], view, select=selected))[1]["kind"] == "preview"
        assert snapshot(user.id)["items"] == [(selected["dish_id"], 1)]
        assert snapshot(user.id)["rules"]["max_total"] == 249
        assert order_count(user.id) == 0


@pytest.mark.parametrize(("text", "known", "unknown"), [
    ("No peanuts, cashews, desserts no more than ₹250", {"peanut"}, {"cashews"}),
    ("Show desserts no more than ₹250, no cashews", set(), {"cashews"}),
    ("No more than two peanuts", {"peanut"}, {"more than"}),
])
def test_food_comparison_preserves_actual_quantitative_and_unknown_restrictions(text, known, unknown):
    from genie.intent import food_declaration
    declaration = food_declaration(text)
    assert declaration.allergens == known
    assert unknown <= declaration.unknown


@pytest.mark.asyncio
async def test_explicit_generic_new_browse_resets_previous_topic_not_durable_food_policy():
    raw, uid = new_eval(diet="veg", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "No peanuts")
        await turn(raw, uid, "Show desserts under 160")
        answer = await turn(raw, uid, "Show me food")
        assert_options(answer)
        task = saved_task(uid)
        assert not task["cuisine"] and not task["query"] and not task["money"]
        assert all("peanut" not in x["allergens"] for x in answer["options"])
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).rules["allergens"] == ["peanut"]
        read_only(answer, raw, uid)


@pytest.mark.parametrize("prompt", [
    "30 मिनट के अंदर", "३० मिनट के अंदर", "Kya 30 min mein mil jayega?",
    "30 min ke bhitar", "30 min ke under aa jayega?",
    "30 min mai delivery chahiye", "30 min wala dikhao", "30 min ya kam",
])
@pytest.mark.asyncio
async def test_hindi_eta_refinement_never_becomes_quantity_or_rupee_minimum(prompt):
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await turn(raw, uid, "Show me desserts under ₹250")
        assert first["kind"] == "options"
        result = await turn(raw, uid, prompt)
        assert result["kind"] == "options", result
        assert all(x["cuisine"] == "Desserts" and x["price"] < 250 and x["eta_minutes"] <= 30 for x in result["options"])
        task = saved_task(uid)
        assert task["quantity"] == 1 and task["minutes"] == 30 and task["money"]["maximum"] == 249
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", [
    "30 min se kam mein aa jayega?", "30 min se pehle mil sakta hai?",
    "30 mins se bhi kam", "under 30 min please", "30 मिनट से कम",
])
async def test_strict_eta_refinement_preserves_price_and_quantity(prompt):
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await turn(raw, uid, "Show me desserts for two under ₹500")
        assert first["kind"] == "options"
        reply = await turn(raw, uid, prompt)
        assert_options(reply, category="Desserts", cap=499, qty=2, eta=29)
        task = saved_task(uid)
        assert task["minutes"] == 29 and task["quantity"] == 2
        assert task["money"]["maximum"] == 499
        read_only(reply, raw, uid)


@pytest.mark.asyncio
async def test_hindi_eta_with_quantity_and_price_remains_separate():
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result = await turn(raw, uid, "Show me desserts for two under ₹400 and 30 मिनट के अंदर")
        assert result["kind"] == "options", result
        assert all(x["cuisine"] == "Desserts" and x["price"] * 2 < 400 and x["eta_minutes"] <= 30 for x in result["options"])
        task = saved_task(uid)
        assert task["quantity"] == 2 and task["minutes"] == 30 and task["money"]["maximum"] == 399
        assert quantities(raw) == (0, {}) and order_count(uid) == 0
