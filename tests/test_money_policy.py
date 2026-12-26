"""Money range and remaining-budget tests over the actual chat/API/MCP graph."""

import pytest

from genie import app as app_mod
from genie import commerce as co
from genie import db as d
from tests.conftest import bearer
from tests.test_api_mcp import mcp_call, mcp_session, web_user
from tests.test_cart_read_policy import current_user, say
from tests.test_contextual_replies import fake_provider  # noqa: F401


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt", "minimum", "maximum", "quantity", "unit", "expect_options"),
    [
        ("Show desserts above 180 and below 250", 181, 249, 1, False, True),
        ("Show me desserts between ₹180 and ₹250", 180, 250, 1, False, True),
        ("Show desserts exactly ₹180", 180, 180, 1, False, False),
        ("Show desserts at least 180", 180, None, 1, False, True),
        ("Hi, kuch meetha hai kya 120 ke under", None, 119, 1, False, True),
        ("Hi, kuch meetha hai kya 100 ke under", None, 99, 1, False, False),
        ("कुछ मीठा १२० से नीचे", None, 119, 1, False, True),
        ("Show desserts under INR 120", None, 119, 1, False, True),
        (
            "Show me Vada Pav from Dosa Cafe 21 under ₹184.50 total for two",
            None,
            184,
            2,
            False,
            True,
        ),
        ("Show me Vada Pav from Dosa Cafe 21 under ₹92.50", None, 92, 1, False, True),
        (
            "Show me Vada Pav from Dosa Cafe 21 for two people under ₹100 each",
            None,
            99,
            2,
            True,
            True,
        ),
        (
            "Show me Vada Pav from Dosa Cafe 21 within ₹0.001 lakh",
            None,
            100,
            1,
            False,
            True,
        ),
        (
            "₹200 in total, not per person: show us Vada Pav for 2 from Dosa Cafe 21",
            None,
            200,
            2,
            False,
            True,
        ),
    ],
)
async def test_explicit_price_boundaries(
    client, prompt, minimum, maximum, quantity, unit, expect_options
):
    raw, _ = web_user(
        city="Delhi" if "Dosa Cafe 21" in prompt else "Bengaluru", diet="veg"
    )
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await say(client, raw, prompt)
        if expect_options:
            assert found["kind"] == "options" and found["options"], found
        else:
            assert found["kind"] in {"no_match", "clarify"} and not found.get(
                "options"
            ), found
        for dish in found.get("options", []):
            value = dish["price"] * (1 if unit else quantity)
            assert minimum is None or value >= minimum, found
            assert maximum is None or value <= maximum, found
        with d.transaction(False) as db:
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt",
    [
        "Show desserts above 250 and below 180",
        "Show desserts above 180 and below 180",
        "Show desserts under -180",
        "Show me Vada Pav from Dosa Cafe 21 under $1",
        "Show me Vada Pav from Dosa Cafe 21 for less than 100 paise",
    ],
)
async def test_impossible_or_unsupported_money_never_widens(client, prompt):
    raw, _ = web_user(city="Delhi" if "Dosa Cafe 21" in prompt else "Bengaluru")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await say(client, raw, prompt)
        assert found["kind"] in {"no_match", "clarify", "blocked"} and not found.get(
            "options"
        ), found
        with d.transaction(False) as db:
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_range_followup_replaces_explicit_bound_and_retains_dessert_topic(client):
    raw, _ = web_user(city="Bengaluru", diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await say(client, raw, "Hi, kuch meetha hai kya 180 ke under")
        assert first["kind"] == "options" and all(
            x["cuisine"] == "Desserts" and x["price"] <= 179 for x in first["options"]
        )
        narrowed = await say(
            client, raw, "Badhiya hai, kya 250 se neeche aur 180 se uper"
        )
        assert narrowed["kind"] == "options" and narrowed["options"], narrowed
        assert all(
            x["cuisine"] == "Desserts" and 181 <= x["price"] <= 249
            for x in narrowed["options"]
        ), narrowed
        lower = await say(client, raw, "What about anything over 180")
        assert lower["kind"] == "options" and lower["options"], lower
        assert all(
            x["cuisine"] == "Desserts" and 181 <= x["price"] <= 249
            for x in lower["options"]
        ), lower
        with d.transaction(False) as db:
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cap", "prompt"),
    [
        (119, "Find something else I can add within my remaining ₹27"),
        (180, "Show one more Vada Pav I can add"),
        (112, "Show options to add another dish to my existing cart"),
    ],
)
async def test_remaining_addon_options_fit_existing_basket_or_refuse(
    client, cap, prompt
):
    raw, _ = web_user(city="Delhi", diet="veg", budget=1000)
    uid = current_user(raw)
    with d.transaction() as db:
        actor = d.identify(db, raw)
        co.change(db, actor, operation="restrict", constraints={"max_total": cap})
        co.change(db, actor, dish_id="D0505")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await say(client, raw, prompt)
        assert found["kind"] in {"no_match", "clarify", "blocked"} and not found.get(
            "options"
        ), found
        with d.transaction(False) as db:
            c = db.get(d.Cart, uid)
            assert c.rules["max_total"] == cap and c.revision == 2
            lines = list(db.scalars(d.select(d.Line).where(d.Line.cart == uid)))
            assert [(line.dish, line.quantity) for line in lines] == [("D0505", 1)]
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_catalogue_min_price_filters_before_pagination_and_validates_ranges(
    client,
):
    raw, _ = web_user(city="Bengaluru", diet="veg")
    params = {
        "cuisine": "Desserts",
        "min_price": 181,
        "max_price": 249,
        "min_dish_rating": 4.8,
        "limit": 2,
    }
    response = await client.get("/api/restaurants", headers=bearer(raw), params=params)
    assert response.status_code == 200 and response.json()["restaurants"]
    assert all(
        181 <= d.DISH[did]["price"] <= 249 and d.DISH[did]["rating"] >= 4.8
        for r in response.json()["restaurants"]
        for did in r["matching_dish_ids"]
    )
    bad = await client.get(
        "/api/restaurants", headers=bearer(raw), params={**params, "min_price": 250}
    )
    assert bad.status_code == 422
    async with (
        app_mod.app.router.lifespan_context(app_mod.app),
        mcp_session(raw) as session,
    ):
        found = await mcp_call(session, "search_restaurants", params)
        assert found["ok"] and found["restaurants"]
        menu = await mcp_call(
            session,
            "get_menu",
            {
                "restaurant_id": found["restaurants"][0]["id"],
                "min_price": 181,
                "max_price": 249,
                "min_dish_rating": 4.8,
            },
        )
        assert (
            menu["ok"]
            and menu["dishes"]
            and all(
                181 <= x["price"] <= 249 and x["rating"] >= 4.8 for x in menu["dishes"]
            )
        )


@pytest.mark.asyncio
async def test_y04_exact_and_positive_remaining_same_restaurant(client):
    raw, _ = web_user(city="Bengaluru", diet="nonveg", budget=5000)
    uid = current_user(raw)
    with d.transaction() as db:
        actor = d.identify(db, raw)
        co.change(db, actor, operation="restrict", constraints={"max_total": 248})
        co.change(db, actor, dish_id="D0010")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await say(
            client, raw, "Show options to add another dish to my existing cart"
        )
        assert found["kind"] == "no_match" and not found.get("options"), found
        with d.transaction(False) as db:
            assert d.DISH["D0010"]["price"] == 228
            assert db.get(d.Cart, uid).rules["max_total"] == 248
            assert db.get(d.Cart, uid).revision == 2
            assert [(x.dish, x.quantity) for x in db.scalars(d.select(d.Line))] == [
                ("D0010", 1)
            ]
            assert not list(db.scalars(d.select(d.Order)))

    other, _ = web_user(city="Delhi", diet="veg", budget=500)
    oid = current_user(other)
    with d.transaction() as db:
        actor = d.identify(db, other)
        co.change(db, actor, operation="restrict", constraints={"max_total": 300})
        co.change(db, actor, dish_id="D0505")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await say(
            client, other, "Show options to add another dish to my existing cart"
        )
        assert found["kind"] == "options" and found["options"], found
        assert all(
            x["price"] <= 208 and x["restaurant_id"] == "R021" for x in found["options"]
        ), found
        refused = await say(
            client, other, "Show options to add another dosa from Dosa Junction 7"
        )
        assert refused["kind"] in {
            "clarify",
            "blocked",
            "no_match",
        } and not refused.get("options")
        with d.transaction(False) as db:
            assert db.get(d.Cart, oid).revision == 2
            assert [
                (x.dish, x.quantity)
                for x in db.scalars(d.select(d.Line).where(d.Line.cart == oid))
            ] == [("D0505", 1)]
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_accepted_read_only_budget_offer_uses_remaining_cart_balance(client):
    raw, _ = web_user(city="Delhi", diet="veg", budget=500)
    uid = current_user(raw)
    with d.transaction() as db:
        actor = d.identify(db, raw)
        co.change(db, actor, operation="restrict", constraints={"max_total": 119})
        co.change(db, actor, dish_id="D0505")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        offer = await say(client, raw, "add D0505")
        assert offer["kind"] == "blocked" and "₹27 remains for an additional item" in offer["text"], offer
        yes = await say(client, raw, "yes")
        assert yes["kind"] == "no_match" and not yes.get("options"), yes
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).revision == 2
            assert db.get(d.Cart, uid).rules["max_total"] == 119
            assert [(x.dish, x.quantity) for x in db.scalars(d.select(d.Line))] == [
                ("D0505", 1)
            ]
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_explicit_unit_cap_is_not_accidentally_persisted_as_basket_total(client):
    raw, _ = web_user(city="Delhi", diet="veg", budget=500)
    uid = current_user(raw)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await say(
            client, raw, "Order two Vada Pav from Dosa Cafe 21 under ₹100 per item"
        )
        assert found["kind"] == "preview" and found["cart"]["total"] == 184, found
        with d.transaction(False) as db:
            assert [(x.dish, x.quantity) for x in db.scalars(d.select(d.Line))] == [
                ("D0505", 2)
            ]
            assert db.get(d.Cart, uid).rules.get("max_total") is None
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_general_browse_does_not_tighten_soft_saved_budget(client):
    raw, _ = web_user(city="Delhi", diet="veg", budget=80)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await say(client, raw, "Show Vada Pav from Dosa Cafe 21")
        assert found["kind"] == "options" and found["options"]
        assert all(x["price"] > 80 for x in found["options"]), found
        with d.transaction(False) as db:
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_hostile_mock_model_cannot_override_explicit_price_cap(
    client,
    fake_provider,  # noqa: F811
):
    _, model, _ = fake_provider
    model.clear()
    model.update(
        query="Vada Pav",
        restaurant="Dosa Cafe 21",
        mode="order",
        spend=1000,
        quantity=1,
    )
    raw, _ = web_user(city="Delhi", diet="veg", budget=500)
    uid = current_user(raw)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await say(
            client, raw, "Add one Vada Pav from Dosa Cafe 21 but do not exceed ₹10"
        )
        assert found["usage"]["live"] is True
        assert found["kind"] in {"no_match", "clarify", "blocked"} and not found.get(
            "options"
        ), found
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).revision == 0 and not db.get(d.Cart, uid).rules
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_mock_wrong_topic_and_provider_failure_preserve_range(
    client,
    fake_provider,  # noqa: F811
):
    _, model, settings = fake_provider
    raw, _ = web_user(city="Bengaluru", diet="veg")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await say(client, raw, "Hi, kuch meetha hai kya 180 ke under")
        assert first["usage"]["live"] and first["kind"] == "options"
        model.clear()
        model.update(
            query="vada pav",
            cuisine="Street Food",
            mode="order",
            spend=9000,
            quantity=9,
        )
        second = await say(
            client, raw, "Badhiya hai, kya 250 se neeche aur 180 se uper"
        )
        assert (
            second["usage"]["live"]
            and second["kind"] == "options"
            and second["options"]
        )
        assert all(
            x["cuisine"] == "Desserts" and 181 <= x["price"] <= 249
            for x in second["options"]
        )
        settings["intent_failure"] = True
        third = await say(client, raw, "What about anything over 180")
        assert not third["usage"]["live"] and third["kind"] == "options"
        assert all(
            x["cuisine"] == "Desserts" and 181 <= x["price"] <= 249
            for x in third["options"]
        )
        with d.transaction(False) as db:
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_refused_quantity_offer_is_one_read_only_addition_not_replacement(client):
    raw, _ = web_user(city="Delhi", diet="veg", budget=500)
    uid = current_user(raw)
    with d.transaction() as db:
        actor = d.identify(db, raw)
        co.change(db, actor, operation="restrict", constraints={"max_total": 250})
        co.change(db, actor, dish_id="D0505")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        offered = await say(client, raw, "make it three")
        assert offered["kind"] == "blocked" and "₹158 remains for an additional item" in offered["text"], (
            offered
        )
        found = await say(client, raw, "yes")
        assert found["kind"] == "options" and found["options"], found
        assert all(
            x["price"] <= 158 and x["restaurant_id"] == "R021" for x in found["options"]
        ), found
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).rules["max_total"] == 250
            assert db.get(d.Cart, uid).revision == 2
            assert [(x.dish, x.quantity) for x in db.scalars(d.select(d.Line))] == [
                ("D0505", 1)
            ]
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt", "minimum", "maximum"),
    [
        ("Show desserts from ₹180 to ₹250", 180, 250),
        ("Show desserts ₹180 to ₹250", 180, 250),
        ("Show desserts 180 to 250 rupees", 180, 250),
        ("Show desserts price range 180 to 250", 180, 250),
        ("Show desserts not under ₹180", 180, None),
        ("Show desserts not over ₹180", None, 180),
    ],
)
async def test_independent_review_ranges_and_negated_comparators(
    client, prompt, minimum, maximum
):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=5000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await say(client, raw, prompt)
        assert answer["kind"] == "options" and answer["options"], answer
        assert all(
            x["cuisine"] == "Desserts"
            and (minimum is None or x["price"] >= minimum)
            and (maximum is None or x["price"] <= maximum)
            for x in answer["options"]
        ), answer
        with d.transaction(False) as db:
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt",
    [
        "Show me 1,000 Vada Pav from Dosa Cafe 21 under 250",
        "Show me 1,00 Vada Pav from Dosa Cafe 21 under 250",
        "Show me 1, 000 Vada Pav from Dosa Cafe 21 under 250",
        "Show me १,००० Vada Pav from Dosa Cafe 21 under 250",
        "Order 1,00 Vada Pav from Dosa Cafe 21 under 250",
    ],
)
async def test_independent_review_grouped_invalid_quantity_never_defaults_to_one(
    client, prompt
):
    raw, _ = web_user(city="Delhi", diet="veg", budget=5000)
    uid = current_user(raw)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await say(client, raw, prompt)
        assert (
            answer["kind"] == "clarify" and "quantity" in answer["text"].casefold()
        ), answer
        assert not answer.get("options")
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).revision == 0
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt",
    [
        "Show desserts under ₹500 but cap it at ₹50",
        "Show desserts under 500 but cap it at 50",
    ],
)
async def test_explicit_second_cap_is_not_mistaken_for_restaurant(client, prompt):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=5000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await say(client, raw, prompt)
        assert answer["kind"] == "no_match" and not answer.get("options"), answer
        assert "restaurant named" not in answer["text"].casefold()


@pytest.mark.asyncio
async def test_compound_explicit_order_cap_alias_keeps_exact_venue_and_hard_limit(
    client,
):
    raw, _ = web_user(city="Delhi", diet="veg", budget=1000)
    uid = current_user(raw)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await say(
            client, raw, "Add Vada Pav from Dosa Cafe 21 under ₹500 but cap it at ₹100"
        )
        assert answer["kind"] == "preview" and answer["cart"]["total"] == 92, answer
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).rules["max_total"] == 100
            assert [
                (line.dish, line.quantity) for line in db.scalars(d.select(d.Line))
            ] == [("D0505", 1)]
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt",
    [
        "Show desserts under ₹250 but max fifty",
        "Show desserts under ₹250 but cap it at fifty",
        "Show desserts under ₹250 but max approx 50.5.2",
        "Show desserts under ₹250 and fifty se kam",
    ],
)
async def test_unresolved_second_bound_never_widens_first(client, prompt):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=5000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await say(client, raw, prompt)
        assert answer["kind"] == "clarify" and not answer.get("options"), answer
        with d.transaction(False) as db:
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_mocked_order_with_unresolved_tighter_second_cap_never_mutates(
    client,
    fake_provider,  # noqa: F811
):
    _, model, _ = fake_provider
    model.clear()
    model.update(
        mode="order", query="Vada Pav", restaurant="Dosa Cafe 21", quantity=1, spend=500
    )
    raw, _ = web_user(city="Delhi", diet="veg", budget=500)
    uid = current_user(raw)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await say(
            client, raw, "Add one Vada Pav from Dosa Cafe 21 under ₹500 but max fifty"
        )
        assert answer["usage"]["live"] is True
        assert answer["kind"] == "clarify" and not answer.get("options"), answer
        assert not any(
            x["name"] in {"add_to_cart", "preview_order", "place_order"}
            for x in answer["trace"]
        )
        with d.transaction(False) as db:
            cart = db.get(d.Cart, uid)
            assert cart.revision == 0 and not cart.rules
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Preview)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt", "expects_options"),
    [
        ("Show desserts no more than ₹250 and not below ₹180", True),
        ("Show desserts under ₹250 but no more than twenty-five", False),
        ("Show desserts under 250 but maxfifty", False),
        ("Show desserts under 250 but <fifty", False),
        ("Show desserts under 250 but cap50", False),
        ("Show desserts under 250 but max 50/100", False),
    ],
)
async def test_price_comparator_never_becomes_durable_food_hold_or_ignored_cap(
    client, prompt, expects_options
):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=5000)
    uid = current_user(raw)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await say(client, raw, prompt)
        if expects_options:
            assert answer["kind"] == "options" and answer["options"], answer
            assert all(
                x["cuisine"] == "Desserts" and 180 <= x["price"] <= 250
                for x in answer["options"]
            )
        else:
            assert answer["kind"] == "clarify" and not answer.get("options"), answer
        with d.transaction(False) as db:
            cart = db.get(d.Cart, uid)
            assert cart.revision == 0 and not cart.rules, cart.rules
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_price_negation_preserves_actual_known_and_unknown_food_declarations(
    client,
):
    known, _ = web_user(city="Bengaluru", diet="veg", budget=5000)
    known_id = current_user(known)
    boundary, _ = web_user(city="Bengaluru", diet="veg", budget=5000)
    boundary_id = current_user(boundary)
    unknown, _ = web_user(city="Bengaluru", diet="veg", budget=5000)
    unknown_id = current_user(unknown)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await say(client, known, "No dairy, show desserts no more than ₹250")
        assert answer["kind"] in {"options", "no_match", "clarify", "blocked"}, answer
        assert all(
            "dairy" not in x["allergens"] and x["price"] <= 250
            for x in answer.get("options", [])
        )
        separate = await say(client, boundary, "No peanuts, desserts no more than ₹250")
        assert separate["kind"] == "options" and separate["options"], separate
        assert all(
            "peanut" not in x["allergens"]
            and x["cuisine"] == "Desserts"
            and x["price"] <= 250
            for x in separate["options"]
        )
        held = await say(
            client, unknown, "Show desserts no more than ₹250 and no cashews"
        )
        assert held["kind"] in {"clarify", "blocked"} and not held.get("options"), held
        assert (
            "cashew" in held["text"].casefold()
            and "more than" not in held["text"].casefold()
        ), held
        with d.transaction(False) as db:
            k = db.get(d.Cart, known_id)
            u = db.get(d.Cart, unknown_id)
            b = db.get(d.Cart, boundary_id)
            assert b.rules["allergens"] == ["peanut"] and not b.rules.get(
                "unverified_food_restriction"
            )
            assert k.rules["allergens"] == ["dairy"] and not k.rules.get(
                "unverified_food_restriction"
            )
            assert u.rules["unverified_food_restriction"] and u.revision > 0
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))
