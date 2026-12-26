"""Read-side cart policy regressions over the real authenticated API/MCP graph."""

import json
import uuid

import pytest

from genie import app as app_mod
from genie import commerce as co
from genie import db as d
from tests.conftest import bearer
from tests.test_api_mcp import mcp_call, mcp_session, web_user


async def say(client, raw, text, cart_id=None):
    response = await client.post(
        "/api/chat",
        headers=bearer(raw),
        json={"text": text, "request_id": uuid.uuid4().hex, "cart_id": cart_id},
    )
    assert response.status_code == 200, response.text
    events = [json.loads(line) for line in response.text.splitlines()]
    assert not any("error" in event for event in events), events
    return next(event["done"] for event in events if "done" in event)


async def reset(client, raw, cart_id=None):
    response = await client.post(
        "/api/chat/reset", headers=bearer(raw), json={"cart_id": cart_id}
    )
    assert response.status_code == 200, response.text


def current_user(raw):
    with d.transaction(False) as db:
        return d.identify(db, raw).id


def group_for(host, *guests):
    with d.transaction() as db:
        owner = d.identify(db, host)
        group = d.Cart(id=d.uid(), owner=owner.id, group=True)
        db.add(group)
        db.flush()
        for raw in guests:
            db.add(d.Member(cart=group.id, user=d.identify(db, raw).id))
        return group.id


@pytest.mark.parametrize(
    ("declaration", "field", "value", "prompt", "accept"),
    [
        (
            "without dairy",
            "allergens",
            ["dairy"],
            "Show me desserts under 500",
            lambda dish: "dairy" not in dish["allergens"],
        ),
        (
            "Keep this whole order vegetarian",
            "diet",
            "veg",
            "Show me chicken under 1000",
            lambda dish: dish["veg_type"] == "veg",
        ),
        (
            "Keep this whole order within 160",
            "max_total",
            160,
            "Show me dosa under 500",
            lambda dish: dish["price"] <= 160,
        ),
        (
            "Keep this whole order within 20 minutes",
            "max_eta",
            20,
            "Show me desserts under 500",
            lambda dish: dish["eta_minutes"] <= 20,
        ),
    ],
)
@pytest.mark.asyncio
async def test_cart_restrictions_filter_discovery_after_actual_reset(
    client,
    declaration,
    field,
    value,
    prompt,
    accept,
):
    raw, _ = web_user(budget=2000)
    uid = current_user(raw)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        if field == "allergens":
            initial = await say(client, raw, "Show me desserts under 400")
            assert initial["kind"] == "options"
        await say(client, raw, declaration)
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).rules[field] == value
        await reset(client, raw)
        found = await say(client, raw, prompt)
        assert found["kind"] in ("options", "no_match", "clarify", "blocked"), found
        assert all(accept(dish) for dish in found.get("options", [])), found
        # A positive-control browse under a compatible restriction also must work.
        control = await say(client, raw, "Show me food")
        assert control["kind"] == "options", control
        assert all(accept(dish) for dish in control["options"]), control
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).rules[field] == value
            assert not list(db.scalars(d.select(d.Line).where(d.Line.cart == uid)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_persisted_cart_allergy_filters_read_only_continuation(client):
    raw, _ = web_user(budget=2000)
    uid = current_user(raw)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await say(client, raw, "without dairy")
        await reset(client, raw)
        no_match = await say(client, raw, "Show me desserts under 1")
        assert no_match["kind"] == "no_match"
        followup = await say(client, raw, "yes")
        assert all(
            "dairy" not in dish["allergens"] for dish in followup.get("options", [])
        )
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).rules["allergens"] == ["dairy"]
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_history_recommendation_filters_other_group_members_allergies(client):
    host, _ = web_user(diet="veg")
    guest, _ = web_user(diet="veg", allergens=["dairy"])
    uid = current_user(host)
    group = group_for(host, guest)
    # Historical synthetic order fixture. No checkout or placement request.
    dish = d.DISH["D0169"]
    with d.transaction() as db:
        checkout = d.Preview(
            id=d.uid(),
            cart=uid,
            owner=uid,
            snapshot={},
            expires=d.now() - 1,
            stage="used",
        )
        db.add(checkout)
        db.flush()
        order = d.Order(
            owner=uid,
            checkout=checkout.id,
            created=d.now() - 5000,
            speed=1.0,
            snapshot={
                "items": [{"dish_id": dish["id"], "mine": True, "shared": False}],
                "total": dish["price"],
                "eta_minutes": 30,
                "restaurant": "Synthetic",
            },
        )
        db.add(order)
        db.flush()
        history_id = order.id
    async with app_mod.app.router.lifespan_context(app_mod.app):
        usual = await say(client, host, "Show my usual")
        assert usual["kind"] == "options" and [x["id"] for x in usual["options"]] == [
            "D0169"
        ]
        restricted = await say(client, host, "Show my usual", group)
        assert restricted["kind"] in ("no_match", "clarify", "blocked"), restricted
        assert not restricted.get("options")
        with d.transaction(False) as db:
            assert not list(db.scalars(d.select(d.Line)))
            assert list(db.scalars(d.select(d.Order.id))) == [history_id]


@pytest.mark.asyncio
async def test_unresolved_hold_after_reset_stops_recommendations(client):
    raw, _ = web_user()
    uid = current_user(raw)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await say(client, raw, "I am allergic to cashews")
        await reset(client, raw)
        found = await say(client, raw, "Show me food")
        assert found["kind"] in ("blocked", "clarify"), found
        assert "ingredient" in found["text"].casefold()
        assert not found.get("options")
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).rules["unverified_food_restriction"]
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_scoped_catalogue_reads_group_policy_not_guest_location(client):
    host, _ = web_user(diet="nonveg", city="Bengaluru", allergens=["dairy"])
    guest, _ = web_user(diet="veg", city="Delhi", allergens=["peanut"])
    other, _ = web_user(diet="jain", city="Mumbai", allergens=["gluten"])
    inbound, _ = web_user()
    group = group_for(host, guest, other)
    async with (
        app_mod.app.router.lifespan_context(app_mod.app),
        mcp_session(guest) as session,
    ):
        kwargs = {"cart_id": group}
        found = await mcp_call(session, "search_restaurants", kwargs)
        assert found["ok"] and found["restaurants"], found
        dishes = [
            d.DISH[did] for r in found["restaurants"] for did in r["matching_dish_ids"]
        ]
        assert dishes and all(x["veg_type"] == "veg" for x in dishes)
        assert all(
            not set(x["allergens"]) & {"dairy", "peanut", "gluten"} for x in dishes
        )
        assert all(r["city"] == "Bengaluru" for r in found["restaurants"])
        shared = await mcp_call(
            session, "search_restaurants", {**kwargs, "shared": True}
        )
        assert shared["ok"] and shared["restaurants"], shared
        shared_dishes = [
            d.DISH[did] for r in shared["restaurants"] for did in r["matching_dish_ids"]
        ]
        assert shared_dishes and all(
            x["jain_friendly"] and x["veg_type"] == "veg" for x in shared_dishes
        )
        menu = await mcp_call(
            session,
            "get_menu",
            {"restaurant_id": found["restaurants"][0]["id"], **kwargs},
        )
        assert menu["ok"] and all(
            not set(x["allergens"]) & {"dairy", "peanut", "gluten"}
            for x in menu["dishes"]
        )
    # Unscoped API remains profile-only and original guest city.
    own = (await client.get("/api/restaurants", headers=bearer(guest))).json()
    assert own["restaurants"] and all(r["city"] == "Delhi" for r in own["restaurants"])
    scoped = await client.get(
        "/api/restaurants", headers=bearer(guest), params={"cart_id": group}
    )
    assert scoped.status_code == 200 and scoped.json()["restaurants"]
    assert all(r["city"] == "Bengaluru" for r in scoped.json()["restaurants"])
    outside = await client.get(
        "/api/restaurants", headers=bearer(inbound), params={"cart_id": group}
    )
    assert outside.status_code == 404 and outside.json()["code"] == "NOT_FOUND"
    denied = await client.get(
        "/api/restaurants/R001/menu", headers=bearer(inbound), params={"cart_id": group}
    )
    assert denied.status_code == 404 and denied.json()["code"] == "NOT_FOUND"
    # A mismatched requested city cannot override the authorized group location.
    city = await client.get(
        "/api/restaurants",
        headers=bearer(guest),
        params={"cart_id": group, "city": "Delhi"},
    )
    assert city.status_code == 409 and city.json()["code"] == "CITY"
    with d.transaction(False) as db:
        assert not list(db.scalars(d.select(d.Line)))
        assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_scoped_read_hard_cap_quantity_and_revision(client):
    raw, _ = web_user(budget=80)
    uid = current_user(raw)
    # Saved profile budget is intentionally relaxable; unscoped and scoped browsing
    # must not exclude all higher-price items unless a hard cart cap applies.
    data = await client.get(
        "/api/restaurants", headers=bearer(raw), params={"cart_id": uid}
    )
    assert data.status_code == 200 and data.json()["restaurants"]
    with d.transaction() as db:
        actor = d.identify(db, raw)
        co.change(db, actor, operation="restrict", constraints={"max_total": 250})
    params = {"cart_id": uid, "quantity": 2, "expected_revision": 1}
    result = await client.get("/api/restaurants", headers=bearer(raw), params=params)
    assert result.status_code == 200 and result.json()["restaurants"], result.text
    assert all(
        d.DISH[did]["price"] * 2 <= 250
        for r in result.json()["restaurants"]
        for did in r["matching_dish_ids"]
    )
    stale = await client.get(
        "/api/restaurants",
        headers=bearer(raw),
        params={**params, "expected_revision": 0},
    )
    assert stale.status_code == 409 and stale.json()["code"] == "STALE"
    with d.transaction(False) as db:
        assert db.get(d.Cart, uid).revision == 1
        assert db.get(d.Cart, uid).rules["max_total"] == 250
        assert not list(db.scalars(d.select(d.Line)))
        assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_guest_declared_diet_private_shared_and_unresolved_hold(client):
    host, _ = web_user(diet="nonveg")
    guest, _ = web_user(diet="nonveg")
    group = group_for(host, guest)
    host_id, guest_id = current_user(host), current_user(guest)
    # Exercise the additive member restriction contract independently of the
    # chat declaration parser owned by the companion food-safety fix.
    with d.transaction() as db:
        member = db.get(d.Member, (group, guest_id))
        member.restrictions = {"diet": "veg", "allergens": ["peanut"]}
        co.invalidate(db, db.get(d.Cart, group))

    async def search(actor, shared=False):
        response = await client.get(
            "/api/restaurants",
            headers=bearer(actor),
            params={"cart_id": group, "shared": shared, "limit": 100},
        )
        assert response.status_code == 200
        dishes = [
            d.DISH[did]
            for r in response.json()["restaurants"]
            for did in r["matching_dish_ids"]
        ]
        assert dishes and all("peanut" not in x["allergens"] for x in dishes)
        return dishes

    assert any(x["veg_type"] == "nonveg" for x in await search(host))
    assert all(x["veg_type"] == "veg" for x in await search(guest))
    assert all(x["veg_type"] == "veg" for x in await search(host, shared=True))
    with d.transaction() as db:
        member = db.get(d.Member, (group, guest_id))
        member.restrictions = {
            **member.restrictions,
            "unverified_food_restriction": True,
        }
        co.invalidate(db, db.get(d.Cart, group))

    for actor in (host, guest):
        response = await client.get(
            "/api/restaurants", headers=bearer(actor), params={"cart_id": group}
        )
        assert (
            response.status_code == 409
            and response.json()["code"] == "UNVERIFIED_ALLERGEN"
        )
        assert guest_id not in response.text and host_id not in response.text
        assert "peanut" not in response.text and "diet" not in response.text
    with d.transaction(False) as db:
        assert not list(db.scalars(d.select(d.Line)))
        assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_runtime_restaurant_availability_not_static_catalogue(client):
    raw, _ = web_user()
    restaurant = d.REST["R013"]
    assert not restaurant["is_open"]
    async with app_mod.app.router.lifespan_context(app_mod.app):
        with d.transaction() as db:
            db.get(d.Restaurant, restaurant["id"]).is_open = True
        try:
            found = await say(client, raw, "Show me options from " + restaurant["name"])
            assert found["kind"] == "options" and found["options"], found
            assert all(x["restaurant_id"] == restaurant["id"] for x in found["options"])
        finally:
            with d.transaction() as db:
                db.get(d.Restaurant, restaurant["id"]).is_open = False
        blocked = await say(client, raw, "Show me options from " + restaurant["name"])
        assert blocked["kind"] == "blocked" and restaurant["name"] in blocked["text"]
        assert not blocked.get("options")
        menu = await client.get(
            "/api/restaurants/R013/menu",
            headers=bearer(raw),
            params={"cart_id": current_user(raw)},
        )
        assert menu.status_code == 200 and not menu.json()["dishes"]
        assert not menu.json()["restaurant"]["is_open"]


@pytest.mark.asyncio
async def test_policy_change_between_search_and_menu_rejects_stale_result(
    client, monkeypatch
):
    from genie.agent import Turn

    raw, _ = web_user()
    uid = current_user(raw)
    original = Turn.tool
    raced = False

    async def tool(turn, name, **args):
        nonlocal raced
        answer = await original(turn, name, **args)
        if name == "search_restaurants" and not raced:
            raced = True
            with d.transaction() as db:
                co.declare_chat_allergens(db, d.identify(db, raw), uid, ["dairy"])
        return answer

    monkeypatch.setattr(Turn, "tool", tool)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        body = {"text": "Show me desserts under 500", "request_id": uuid.uuid4().hex}
        response = await client.post("/api/chat", headers=bearer(raw), json=body)
        assert response.status_code == 200
        events = [json.loads(line) for line in response.text.splitlines()]
        assert raced
        assert not any("done" in event for event in events), events
        assert any(event.get("code") == "CHAT_STALE" and "error" in event for event in events), events
        # Superseded request cannot run again under the same ID.
        retry = await client.post("/api/chat", headers=bearer(raw), json=body)
        assert retry.status_code == 409
        assert retry.json()["code"] == "CHAT_RECOVERY_REQUIRED"
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).rules["allergens"] == ["dairy"]
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_group_weather_uses_owner_delivery_city_at_most_once(client, monkeypatch):
    from genie import agent

    host, _ = web_user(city="Bengaluru")
    guest, _ = web_user(city="Delhi")
    group = group_for(host, guest)
    calls = []

    async def unavailable(city):
        calls.append(city)

    monkeypatch.setattr(agent, "weather", unavailable)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await say(client, guest, "Show me dosa under 500", group)
        assert found["kind"] == "options" and found["options"]
        assert calls == ["Bengaluru"], calls
        assert all(
            d.REST[x["restaurant_id"]]["city"] == "Bengaluru" for x in found["options"]
        )
        with d.transaction(False) as db:
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.asyncio
async def test_free_form_shared_group_browse_is_not_private_or_mutating(client):
    host, _ = web_user(diet="nonveg")
    guest, _ = web_user(diet="jain")
    group = group_for(host, guest)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        # A host's private chicken request remains valid even with a Jain guest.
        for private_prompt in (
            "Show me chicken",
            "Show me chicken for myself",
            "Show me chicken for myself in our group cart",
        ):
            own = await say(client, host, private_prompt, group)
            assert own["kind"] == "options" and own["options"], own
            assert all(x["veg_type"] == "nonveg" for x in own["options"])
        for prompt in (
            "Find me chicken to share with everyone",
            "Show chicken dishes for the whole group",
            "Show a chicken meal for all of us",
            "Chicken sab ke liye",
            "Chicken सबके लिए",
            "Add chicken to share with everyone",
            "Show chicken for the group",
            "Chicken hum dono ke liye",
            "Chicken for both of us",
            "Show chicken for two people in our cart",
            "What could we order from this restaurant",
            "Chicken हमारे लिए",
        ):
            shared = await say(client, host, prompt, group)
            assert shared["kind"] == "clarify" and "shared dishes" in shared["text"], (
                shared
            )
            assert not shared.get("options")
            assert not any(
                call["name"] in {"add_to_cart", "preview_order", "place_order"}
                for call in shared["trace"]
            )
            # A stale private recommendation must not be silently selected.
            followup = await say(client, host, "add it", group)
            assert followup["kind"] == "clarify" and not followup.get("options")
        with d.transaction(False) as db:
            cart = db.get(d.Cart, group)
            assert cart.revision == 0 and not cart.rules
            assert not list(db.scalars(d.select(d.Line)))
            assert not list(db.scalars(d.select(d.Order)))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("show chicken", "private"),
        ("show all chicken options", "private"),
        ("show chicken under 250", "private"),
        ("show two chicken dishes", "private"),
        ("show chicken for one person", "private"),
        ("show chicken for myself in our group cart", "private"),
        ("show chicken for me, not to share", "private"),
        ("show chicken mere liye", "private"),
        ("show chicken मेरे लिए", "private"),
        ("what about our usual", "shared_or_uncertain"),
        ("we are craving something", "shared_or_uncertain"),
        ("show chicken for the group", "shared_or_uncertain"),
        ("find a meal for 12", "shared_or_uncertain"),
        ("find a meal 3 pax", "shared_or_uncertain"),
        ("chicken for all", "shared_or_uncertain"),
        ("show options for the table", "shared_or_uncertain"),
        ("show chicken for a couple", "shared_or_uncertain"),
        ("find a dish for two people", "shared_or_uncertain"),
        ("find a dish for myself and my friends", "shared_or_uncertain"),
        ("find a dish for myself and all of us", "shared_or_uncertain"),
        ("hum dono ke liye", "shared_or_uncertain"),
        ("hamare liye chicken", "shared_or_uncertain"),
        ("दोनों के लिए चिकन", "shared_or_uncertain"),
        ("हमारे लिए चिकन", "shared_or_uncertain"),
    ],
)
def test_group_browse_scope(text, expected):
    from genie.policy import group_browse_scope

    assert group_browse_scope(text) == expected
