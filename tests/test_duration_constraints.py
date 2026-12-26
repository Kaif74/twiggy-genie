"""Regressions for typed time/money/count roles at real chat and MCP boundaries."""

import pytest

from genie import app as app_mod
from genie import db as d
from genie.intent import eta_limit
from genie.money import parse_browse_quantity, parse_money
from tests.test_agent import new_eval, order_count, quantities, turn
from tests.test_api_mcp import web_user
from tests.test_cart_read_policy import current_user, say
from tests.test_contextual_replies import fake_provider  # noqa: F401
from tests.test_typed_browse_task import saved_task


@pytest.mark.parametrize(
    ("text", "eta", "price", "qty"),
    [
        ("Within 30 to 40 minutes", 40, None, None),
        ("Within 30-40 minutes", 40, None, None),
        ("Show desserts within 30–40 minutes under ₹250", 40, 249, None),
        ("Between 30 and 40 minutes", 40, None, None),
        ("Within 24.5 minutes", 24, None, None),
        ("under 24.5 minutes", 24, None, None),
        ("under 24 minutes", 23, None, None),
        ("Show dosa within five minutes", 5, None, None),
        ("Show desserts within twenty minutes", 20, None, None),
        ("Show dosa paanch minute mein", 5, None, None),
        ("Show dosa पाँच मिनट में", 5, None, None),
        ("Show dosa within ५ मिनट", 5, None, None),
        ("Show desserts within twenty-five minutes under ₹250", 25, 249, None),
        (
            "Show me 2 Vada Pav from Dosa Cafe 21 under ₹250 total within 30-40 minutes",
            40,
            249,
            2,
        ),
        ("30 min ke andar, min ₹120 and under ₹250", 30, 249, None),
        ("30 min se kam, min ₹180", 29, None, None),
        ("30 min se zyada nahi", 30, None, None),
        ("30 min ya kam", 30, None, None),
        ("within half an hour", 30, None, None),
        ("within 0.5 hours", 30, None, None),
        ("within 1500 seconds", 25, None, None),
        ("Show desserts under 250 and 2 items", None, 249, 2),
        ("Show desserts under 250 and 30 minutes", 30, 249, None),
        ("Show desserts under ₹250 and 30 minutes", 30, 249, None),
        ("Show desserts within 30 to 40 minutes and ₹250", 40, 250, None),
        ("no greater than 30 minutes", 30, None, None),
    ],
)
def test_duration_role_parser_keeps_other_numeric_slots(text, eta, price, qty):
    duration = eta_limit(text)
    money = parse_money(text)
    count = parse_browse_quantity(text)
    assert duration == eta
    assert not money.error, money.error
    assert (money.money.maximum if money.money else None) == price
    assert not count.error and count.quantity == qty


@pytest.mark.parametrize(
    "prompt",
    [
        "Within 30 to 40 minutes",
        "Within 30-40 minutes",
        "Within 30–40 minutes",
        "Between 30 and 40 minutes",
    ],
)
@pytest.mark.asyncio
async def test_eta_range_refinement_never_changes_money_or_quantity(client, prompt):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    uid = current_user(raw)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await say(client, raw, "Show desserts under ₹250")
        assert first["kind"] == "options"
        result = await say(client, raw, prompt)
        assert result["kind"] == "options" and result["options"], result
        assert all(
            x["cuisine"] == "Desserts" and x["price"] < 250 and x["eta_minutes"] <= 40
            for x in result["options"]
        )
        task = saved_task(uid)
        assert (
            task["money"]["maximum"] == 249
            and task["minutes"] == 40
            and task["quantity"] == 1
        )
        last = await say(client, raw, "Within 25 minutes")
        assert last["kind"] == "options" and last["options"], last
        assert all(
            x["cuisine"] == "Desserts" and x["price"] < 250 and x["eta_minutes"] <= 25
            for x in last["options"]
        )
        assert saved_task(uid)["money"]["maximum"] == 249
        with d.transaction(False) as db:
            cart = db.get(d.Cart, uid)
            assert not cart.rules and cart.revision == 0
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.asyncio
async def test_fractional_eta_not_truncated_to_last_digit_after_complete_money():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "Show desserts under ₹250")
        answer = await turn(raw, uid, "Within 24.5 minutes")
        assert answer["kind"] == "options" and answer["options"], answer
        assert all(
            x["eta_minutes"] <= 24 and x["cuisine"] == "Desserts" and x["price"] < 250
            for x in answer["options"]
        )
        assert saved_task(uid)["minutes"] == 24
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.parametrize(
    "prompt",
    [
        "Show dosa within five minutes",
        "Show dosa under ₹500 within five minutes",
        "Show dosa paanch minute mein",
        "Show dosa पाँच मिनट में",
        "Show desserts within twenty minutes",
    ],
)
@pytest.mark.asyncio
async def test_explicit_verbal_eta_is_not_ignored(client, prompt):
    raw, _ = web_user(city="Bengaluru", diet="veg")
    uid = current_user(raw)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await say(client, raw, prompt)
        assert answer["kind"] == "no_match" and not answer.get("options"), answer
        assert saved_task(uid)["minutes"] == (20 if "twenty" in prompt else 5)
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.asyncio
async def test_mock_correct_eta_and_hostile_price_cannot_change_literal_slots(
    fake_provider,  # noqa: F811
):
    raw, uid = new_eval(diet="veg")
    calls, model, _ = fake_provider
    async with app_mod.app.router.lifespan_context(app_mod.app):
        model.clear()
        model.update(
            {
                "query": "dosa",
                "mode": "search",
                "minutes": 5,
                "spend": 500,
                "quantity": 9,
            }
        )
        answer = await turn(raw, uid, "Show dosa within five minutes", live=True)
        assert answer["kind"] == "no_match" and not answer.get("options"), answer
        assert (
            calls
            and saved_task(uid)["minutes"] == 5
            and saved_task(uid)["quantity"] == 1
        )
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.parametrize(
    "prompt",
    [
        "Within 24..5 minutes",
        "Within -5 minutes",
        "Within 30/40 minutes",
        "Within 30 to 20 minutes",
        "Within a couple of minutes",
        "At least 30 minutes",
        "Not under 30 minutes",
        "30 min se kam nahi",
        "30 min se zyada",
        "Within 30 minutes or 40 minutes",
        "Within 1 hour 30 minutes",
        "Within 1 hour and 30 minutes",
        "Within one and a half hours",
        "Within ₹30 minutes",
        "Within 30 minutes or under ₹250",
        "Within 30 minutes or ₹250",
        "ETA 30",
    ],
)
@pytest.mark.asyncio
async def test_unsupported_or_lower_only_duration_clarifies_without_browse_or_cart_mutation(
    prompt,
):
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await turn(raw, uid, "Show desserts under ₹250")
        assert first["kind"] == "options"
        prior = saved_task(uid)
        answer = await turn(raw, uid, prompt)
        assert answer["kind"] == "clarify" and not answer.get("options"), answer
        assert saved_task(uid) == prior
        with d.transaction(False) as db:
            cart = db.get(d.Cart, uid)
            assert cart.revision == 0 and not cart.rules
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.asyncio
async def test_time_range_mixed_with_price_qty_and_hard_limit_stays_independent(client):
    raw, _ = web_user(city="Delhi", diet="veg", budget=500)
    uid = current_user(raw)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await say(client, raw, "set limit 200")
        result = await say(
            client,
            raw,
            "Show me 2 Vada Pav from Dosa Cafe 21 under ₹250 total within 30-40 minutes",
        )
        assert result["kind"] == "options" and result["options"], result
        assert all(
            x["price"] * 2 <= 200 and x["eta_minutes"] <= 40 and "Vada Pav" in x["name"]
            for x in result["options"]
        )
        task = saved_task(uid)
        assert (
            task["quantity"] == 2
            and task["money"]["maximum"] == 249
            and task["minutes"] == 40
        )
        result = await say(client, raw, "Within 30 minutes")
        assert result["kind"] == "options" and result["options"]
        assert all(
            x["price"] * 2 <= 200 and x["eta_minutes"] <= 30 for x in result["options"]
        )
        assert (
            saved_task(uid)["quantity"] == 2
            and saved_task(uid)["money"]["maximum"] == 249
        )
        with d.transaction(False) as db:
            cart = db.get(d.Cart, uid)
            assert cart.rules["max_total"] == 200 and cart.revision == 1
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.asyncio
async def test_money_pair_with_no_time_unit_keeps_real_price_role():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        out = await turn(raw, uid, "Show desserts ₹30 to ₹40")
        assert out["kind"] == "no_match"
        task = saved_task(uid)
        assert (
            task["money"]["minimum"] == 30
            and task["money"]["maximum"] == 40
            and task["minutes"] is None
        )
        result = await turn(raw, uid, "Under ₹250")
        assert result["kind"] == "options"
        assert all(
            x["cuisine"] == "Desserts" and 30 <= x["price"] < 250
            for x in result["options"]
        )
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt",
    [
        "Add one Vada Pav from Dosa Cafe 21 within five minutes",
        "Add one Vada Pav from Dosa Cafe 21 within 5 minutes",
        "Add one Vada Pav from Dosa Cafe 21 within 24..5 minutes",
        "Add one Vada Pav from Dosa Cafe 21 at least 30 minutes",
        "Add one Vada Pav from Dosa Cafe 21 within 5 minutes or 40 minutes",
    ],
)
async def test_explicit_impossible_or_unresolved_eta_never_authorizes_preview(prompt):
    raw, uid = new_eval(diet="veg", city="Delhi", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await turn(raw, uid, prompt)
        assert answer["kind"] in ("clarify", "no_match", "blocked") and not answer.get(
            "options"
        ), answer
        assert quantities(raw) == (0, {}) and order_count(uid) == 0
        with d.transaction(False) as db:
            assert not list(db.scalars(d.select(d.Preview)))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt",
    [
        "Show me Vada Pav for 2-3 people under ₹250",
        "Show me 2 to 3 servings of Vada Pav under ₹250",
        "Show me Vada Pav for 2 to 3 under ₹250",
    ],
)
async def test_unresolved_count_range_does_not_become_money_or_one_item(prompt):
    raw, uid = new_eval(diet="veg", city="Delhi", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await turn(raw, uid, prompt)
        assert answer["kind"] == "clarify" and not answer.get("options"), answer
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.parametrize(
    ("prompt", "eta"),
    [
        ("within 1 h", 60),
        ("within 1h", 60),
        ("within 30 m", 30),
        ("within 30m", 30),
        ("within 1500s", 25),
        ("within 1500 s", 25),
    ],
)
def test_explicit_delivery_shorthand_never_becomes_money(prompt, eta):
    assert eta_limit(prompt) == eta
    price = parse_money(prompt)
    assert price.money is None and not price.error
    assert not parse_browse_quantity(prompt).explicit


@pytest.mark.asyncio
async def test_short_unit_followup_keeps_prior_price_and_topic():
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "Show desserts under ₹250")
        result = await turn(raw, uid, "Within 1 h")
        assert result["kind"] == "options" and result["options"], result
        assert all(
            x["cuisine"] == "Desserts" and x["price"] < 250 and x["eta_minutes"] <= 60
            for x in result["options"]
        )
        task = saved_task(uid)
        assert task["money"]["maximum"] == 249 and task["minutes"] == 60
        result = await turn(raw, uid, "Within 30 m")
        assert result["kind"] == "options" and result["options"]
        assert all(
            x["price"] < 250 and x["eta_minutes"] <= 30 for x in result["options"]
        )
        assert saved_task(uid)["money"]["maximum"] == 249
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.asyncio
async def test_quarter_hour_and_later_one_hour_keep_the_price_and_dessert_topic(client):
    raw, _ = web_user(city="Bengaluru", diet="veg")
    uid = current_user(raw)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        out = await say(
            client, raw, "Show desserts under ₹250 within a quarter of an hour"
        )
        assert out["kind"] == "no_match" and not out.get("options"), out
        task = saved_task(uid)
        assert (
            task["cuisine"] == "Desserts"
            and task["money"]["maximum"] == 249
            and task["minutes"] == 15
        )
        result = await say(client, raw, "Within an hour")
        assert result["kind"] == "options" and result["options"], result
        assert all(
            x["cuisine"] == "Desserts" and x["price"] < 250 and x["eta_minutes"] <= 60
            for x in result["options"]
        )
        assert saved_task(uid)["money"]["maximum"] == 249
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt",
    [
        "Show dosa in 5m",
        "Show dosa 5m mein",
        "Show dosa in 5m under ₹500",
        "Show dosa deliver in 5m",
        "Show dosa in 2mins",
    ],
)
async def test_explicit_compact_read_eta_never_returns_late_dishes(prompt):
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await turn(raw, uid, prompt)
        assert answer["kind"] == "no_match" and not answer.get("options"), answer
        assert saved_task(uid)["minutes"] == (2 if "2mins" in prompt else 5)
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt",
    [
        "Show dosa by 12:30",
        "Show dosa by 12 : 30",
        "Show dosa by 5pm",
        "Show dosa by 5 p.m.",
        "Show dosa by noon",
        "Show dessert under ₹30m",
        "Show dosa covering 5 m long",
        "Show dosa within 30 m of my location",
    ],
)
async def test_unsupported_clock_currency_or_distance_clarifies_without_mutation(
    prompt,
):
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "Show desserts under ₹250")
        prior = saved_task(uid)
        answer = await turn(raw, uid, prompt)
        assert answer["kind"] == "clarify" and not answer.get("options"), answer
        assert saved_task(uid) == prior
        with d.transaction(False) as db:
            cart = db.get(d.Cart, uid)
            assert cart.revision == 0 and not cart.rules
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt",
    [
        "Add one Vada Pav from Dosa Cafe 21 in 5m",
        "Add one Vada Pav from Dosa Cafe 21 5m mein",
        "Add one Vada Pav from Dosa Cafe 21 by 12:30",
    ],
)
async def test_impossible_compact_or_unsupported_clock_add_remains_no_write(prompt):
    raw, uid = new_eval(diet="veg", city="Delhi", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await turn(raw, uid, prompt)
        assert answer["kind"] in ("clarify", "no_match", "blocked") and not answer.get(
            "options"
        ), answer
        assert quantities(raw) == (0, {}) and order_count(uid) == 0
        with d.transaction(False) as db:
            assert not list(db.scalars(d.select(d.Preview)))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt",
    [
        "Show desserts no more than 5m",
        "Show desserts no more than 5m mein",
        "Show desserts no more than 5m में",
        "Show desserts no more than 5m or under ₹250",
        "No more than 1 h",
    ],
)
async def test_nonfood_compact_comparison_never_records_an_allergen_hold(prompt):
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "Show desserts under ₹250")
        answer = await turn(raw, uid, prompt)
        assert answer["kind"] in ("clarify", "no_match") and not answer.get(
            "options"
        ), answer
        with d.transaction(False) as db:
            cart = db.get(d.Cart, uid)
            assert cart.rules == {} and cart.revision == 0
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


def test_compact_comparison_keeps_genuine_food_avoidance():
    from genie.intent import food_declaration
    from genie.money import neutralize_price_comparators_for_food

    text = "No more than 5m of cake"
    assert neutralize_price_comparators_for_food(text) == text
    assert food_declaration("No more than five peanuts").allergens == {"peanut"}
    mixed = food_declaration("No more than 5m mein, no peanuts")
    assert mixed.allergens == {"peanut"} and not mixed.unknown


@pytest.mark.asyncio
async def test_compact_time_and_real_food_declarations_keep_separate_persistence():
    raw, uid = new_eval(diet="veg")
    ambiguous_raw, ambiguous_uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        mixed = await turn(raw, uid, "Show desserts no more than 5m mein, no peanuts")
        assert mixed["kind"] in ("clarify", "no_match") and not mixed.get("options"), (
            mixed
        )
        with d.transaction(False) as db:
            cart = db.get(d.Cart, uid)
            assert cart.rules["allergens"] == ["peanut"] and not cart.rules.get(
                "unverified_food_restriction"
            )
            assert cart.revision > 0
        held = await turn(ambiguous_raw, ambiguous_uid, "No more than 5m of cake")
        assert held["kind"] in ("clarify", "blocked") and not held.get("options"), held
        with d.transaction(False) as db:
            cart = db.get(d.Cart, ambiguous_uid)
            assert cart.rules.get("unverified_food_restriction")
        assert quantities(raw) == (0, {}) and quantities(ambiguous_raw) == (0, {})
        assert order_count(uid) == 0 and order_count(ambiguous_uid) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt",
    [
        "Show desserts no more than 5m or 30 minutes",
        "Show desserts no more than 5m or 6m",
        "Show desserts no more than 5m and 2 items",
        "Show desserts no more than 5m, 2 items",
        "Show desserts no more than 30m from my address",
    ],
)
async def test_compact_nonfood_continuation_never_creates_unverified_ingredient(prompt):
    raw, uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await turn(raw, uid, "Show desserts under ₹250")
        assert first["kind"] == "options"
        prior = saved_task(uid)
        answer = await turn(raw, uid, prompt)
        assert answer["kind"] == "clarify" and not answer.get("options"), answer
        assert saved_task(uid) == prior
        with d.transaction(False) as db:
            cart = db.get(d.Cart, uid)
            assert not cart.rules and cart.revision == 0
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.parametrize(
    "text",
    [
        "Do you have anything under ₹160?",
        "Do we have desserts under ₹160?",
        "Do not add anything under ₹160",
        "Do they have food under ₹160?",
    ],
)
def test_english_auxiliary_do_is_not_hindi_count(text):
    quantity = parse_browse_quantity(text)
    assert not quantity.error and not quantity.explicit and quantity.quantity is None


@pytest.mark.parametrize(
    "text",
    [
        "do dessert under ₹250",
        "do logon ke liye under ₹250",
        "Do you have 2 desserts under ₹250?",
    ],
)
def test_explicit_two_count_keeps_hindi_and_english(text):
    quantity = parse_browse_quantity(text)
    assert not quantity.error and quantity.explicit and quantity.quantity == 2


@pytest.mark.asyncio
async def test_english_auxiliary_followup_keeps_active_dessert_and_one_item(client):
    raw, _ = web_user(city="Bengaluru", diet="veg")
    uid = current_user(raw)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await say(client, raw, "Show desserts under ₹250")
        assert first["kind"] == "options"
        answer = await say(client, raw, "Do you have anything under ₹160?")
        assert answer["kind"] == "options" and answer["options"], answer
        assert all(
            x["cuisine"] == "Desserts" and x["price"] < 160 for x in answer["options"]
        )
        task = saved_task(uid)
        assert (
            task["quantity"] == 1
            and task["money"]["maximum"] == 159
            and task["cuisine"] == "Desserts"
        )
        assert quantities(raw) == (0, {}) and order_count(uid) == 0


def test_compact_quantity_continuations_preserve_real_food_ambiguity():
    from genie.intent import food_declaration
    from genie.money import neutralize_price_comparators_for_food

    for prompt in (
        "No more than 5m of cake",
        "No more than 5m and 2 servings of cashews",
        "No more than 5m, 2 peanuts",
    ):
        assert neutralize_price_comparators_for_food(prompt) == prompt
    known = food_declaration("Show desserts no more than 5m or 30 minutes, no peanuts")
    assert known.allergens == {"peanut"} and not known.unknown


@pytest.mark.asyncio
async def test_second_numeric_role_disjunction_preserves_only_real_food_policy():
    raw, uid = new_eval(diet="veg")
    unknown_raw, unknown_uid = new_eval(diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result = await turn(
            raw, uid, "Show desserts no more than 5m or 30 minutes, no peanuts"
        )
        assert result["kind"] == "clarify" and not result.get("options"), result
        with d.transaction(False) as db:
            rules = db.get(d.Cart, uid).rules
            assert rules.get("allergens") == ["peanut"] and not rules.get(
                "unverified_food_restriction"
            )
        held = await turn(
            unknown_raw, unknown_uid, "No more than 5m and 2 servings of cashews"
        )
        assert held["kind"] in ("clarify", "blocked") and not held.get("options"), held
        with d.transaction(False) as db:
            assert db.get(d.Cart, unknown_uid).rules.get("unverified_food_restriction")
        assert quantities(raw) == (0, {}) and quantities(unknown_raw) == (0, {})
        assert order_count(uid) == 0 and order_count(unknown_uid) == 0
