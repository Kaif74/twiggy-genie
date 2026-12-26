"""Genie graph conversations over the real in-process MCP transport."""

import json
import uuid

import httpx
import pytest

from genie import agent
from genie import app as app_mod
from genie import commerce as co
from genie import db as d
from genie import tools as t
from genie.catalog import Profile
from tests.conftest import BASE_URL


def new_eval(**overrides):
    raw = {
        "diet": "nonveg",
        "allergens": [],
        "city": "Bengaluru",
        "budget": 5000,
        "address": "14 Church Street, Bengaluru 560001",
    }
    raw.update(overrides)
    with d.transaction() as db:
        user, token = d.make_user(db, Profile(**raw).model_dump())
        return token, user.id


def request_id():
    return "req-" + uuid.uuid4().hex[:10]


async def turn(raw, user_id, text, cart_id=None, rid=None, notify=None, live=False):
    with d.transaction(False) as db:
        user = db.get(d.User, user_id)
    return await agent.conversation(
        raw,
        user,
        text,
        rid or request_id(),
        cart_id,
        app=app_mod.app,
        base=BASE_URL,
        notify=notify,
        live=live,
    )


def tool(cls, raw, fn, **args):
    holder = t.bearer.set(raw)
    try:
        return t.call(cls, fn, **args)
    finally:
        t.bearer.reset(holder)


def order_count(user_id):
    with d.transaction(False) as db:
        return len(list(db.scalars(d.select(d.Order).where(d.Order.owner == user_id))))


def cart_for(user_id, cart_id=None):
    with d.transaction(False) as db:
        return db.get(d.Cart, cart_id or user_id)


@pytest.mark.asyncio
async def test_hinglish_search_then_add_uses_same_restrictions():
    raw, user_id = new_eval(diet="nonveg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await turn(
            raw,
            user_id,
            "₹300 ke andar kuch teekha veg, peanut bilkul nahi, 30 minute mein",
        )
        assert found["kind"] == "options" and found["options"]
        assert found["text"] == "Yeh options kaise hain?"
        for dish in found["options"]:
            assert dish["price"] <= 299
            assert dish["veg_type"] == "veg"
            assert "peanut" not in dish["allergens"]
            assert dish["spice_level"] >= 4
            assert dish["eta_minutes"] <= 30
        chosen = found["options"][0]["id"]
        added = await turn(raw, user_id, "add it")
        assert added["kind"] == "preview"
        items = added["cart"]["items"]
        assert len(items) == 1 and items[0]["dish_id"] == chosen
        assert added["cart"]["total"] <= 299
        assert added["cart"]["blockers"] == []
        assert order_count(user_id) == 0


@pytest.mark.asyncio
async def test_quantity_followup_uses_context_and_reviews_changed_total():
    raw, user_id = new_eval()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await turn(raw, user_id, "add D0001")
        assert first["kind"] == "preview" and first["cart"]["total"] == 343
        doubled = await turn(raw, user_id, "make it two")
        assert doubled["kind"] == "preview"
        assert doubled["cart"]["total"] == 686
        assert doubled["cart"]["items"][0]["quantity"] == 2
        placed = await turn(raw, user_id, "yes")
        assert placed["kind"] == "order"
        assert placed["order"]["total"] == 686
        assert order_count(user_id) == 1


@pytest.mark.asyncio
async def test_quantity_with_two_target_lines_asks_one_clarifying_question():
    raw, user_id = new_eval()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, user_id, "add D0001")
        await turn(raw, user_id, "add D0005")
        ambiguous = await turn(raw, user_id, "make it two")
        assert ambiguous["kind"] == "clarify"
        assert "Which item" in ambiguous["text"]
        later_yes = await turn(raw, user_id, "yes")
        assert later_yes["kind"] == "clarify"
        assert order_count(user_id) == 0


@pytest.mark.asyncio
async def test_swap_less_spicy_and_rejected_swap_preserve_safety():
    raw, user_id = new_eval()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, user_id, "add D0001")
        milder = await turn(raw, user_id, "swap that for something less spicy")
        assert milder["kind"] == "preview"
        line = milder["cart"]["items"][0]
        assert line["dish_id"] != "D0001"
        assert d.DISH[line["dish_id"]]["spice_level"] <= 3
        assert d.DISH[line["dish_id"]]["restaurant_id"] == "R001"

    raw2, user2 = new_eval()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw2, user2, "add D0001")
        rejected = await turn(raw2, user2, "swap with prawn curry")
        assert rejected["kind"] == "no_match"
        assert order_count(user2) == 0
        with d.transaction(False) as db:
            lines = list(db.scalars(d.select(d.Line).where(d.Line.cart == user2)))
            assert [line.dish for line in lines] == ["D0001"]
        declined = await turn(raw2, user2, "no")
        assert declined["kind"] == "declined"
        assert order_count(user2) == 0


@pytest.mark.asyncio
async def test_declined_corrected_or_abandoned_preview_never_charges_later_yes():
    raw, user_id = new_eval()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, user_id, "add D0001")
        no = await turn(raw, user_id, "no")
        assert no["kind"] == "declined"
        after_no = await turn(raw, user_id, "yes")
        assert after_no["kind"] == "clarify" and order_count(user_id) == 0

        await turn(raw, user_id, "add D0001")
        unrelated = await turn(raw, user_id, "something nice")
        assert unrelated["kind"] == "clarify"
        after_unrelated = await turn(raw, user_id, "yes")
        assert after_unrelated["kind"] == "clarify"
        assert order_count(user_id) == 0

        await turn(raw, user_id, "make it two")
        corrected = await turn(raw, user_id, "actually make it three")
        assert corrected["kind"] == "preview"
        assert corrected["cart"]["items"][0]["quantity"] == 3
        assert order_count(user_id) == 0
        charged = await turn(raw, user_id, "yes")
        assert charged["kind"] == "order" and charged["order"]["total"] == 1029
        assert order_count(user_id) == 1


@pytest.mark.asyncio
async def test_budget_challenge_is_one_order_and_fixed_chat_cap_survives_edit():
    raw, user_id = new_eval(budget=300)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        challenged = await turn(raw, user_id, "add D0001")
        assert challenged["kind"] == "budget"
        assert "343" in challenged["text"] and "300" in challenged["text"]
        approved = await turn(raw, user_id, "yes")
        assert approved["kind"] == "preview" and approved["cart"]["total"] == 343
        placed = await turn(raw, user_id, "yes")
        assert placed["kind"] == "order" and placed["order"]["total"] == 343
        assert order_count(user_id) == 1
        again = await turn(raw, user_id, "add D0001")
        assert again["kind"] == "budget"

    capped, capped_id = new_eval(budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        limited = await turn(capped, capped_id, "set limit 500")
        assert limited["kind"] == "cart"
        await turn(capped, capped_id, "add D0001")
        blocked = await turn(capped, capped_id, "make it two")
        assert blocked["kind"] == "blocked"
        assert "500" in blocked["text"]
        stored = cart_for(capped_id)
        assert stored.rules["max_total"] == 500
        assert order_count(capped_id) == 0
        offered = await turn(capped, capped_id, "yes")
        # The original basket already costs ₹343. The old recommendation
        # used the entire ₹500 as a new allowance, not the ₹157 remainder,
        # and could suggest another restaurant. The pinned restaurant has
        # no additional dish at ₹157 or less; report no match truthfully.
        assert offered["kind"] == "no_match" and "157" in offered["text"]
        assert quantities(capped) == (343, {"D0001": 1})
        assert cart_for(capped_id).rules["max_total"] == 500
        assert order_count(capped_id) == 0


@pytest.mark.asyncio
async def test_feasible_high_value_order_requires_two_yes_turns():
    raw, user_id = new_eval(city="Hyderabad", budget=4000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        preview = await turn(raw, user_id, "order 10 paneer biryanis")
        assert preview["kind"] == "preview"
        assert preview["cart"]["total"] > 2000
        first = await turn(raw, user_id, "yes")
        assert first["kind"] == "second"
        assert order_count(user_id) == 0
        second = await turn(raw, user_id, "yes")
        assert second["kind"] == "order"
        assert second["order"]["total"] == preview["cart"]["total"]
        assert order_count(user_id) == 1


@pytest.mark.asyncio
async def test_restaurant_targeting_rejects_unknown_closed_and_preserves_address():
    raw, user_id = new_eval(address="14 Church Street, Bengaluru 560099")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        options = await turn(raw, user_id, "order from Dosa Junction 7")
        assert options["kind"] == "options" and options["options"]
        assert all(x["restaurant_id"] == "R007" for x in options["options"])
        assert not tool(t.Basket, raw, co.cart).items
        assert order_count(user_id) == 0
        target = await turn(raw, user_id, "add it")
        assert target["kind"] == "preview"
        with d.transaction(False) as db:
            line = db.scalar(d.select(d.Line).where(d.Line.cart == user_id))
            assert d.DISH[line.dish]["restaurant_id"] == "R007"
            user = db.get(d.User, user_id)
            assert user.profile["address"] == "14 Church Street, Bengaluru 560099"
        assert "Dosa Junction 7" == target["cart"]["restaurant"]
        assert "Baker" not in target["cart"]["destination"]
        assert "Church" not in target["cart"]["destination"]
        assert target["cart"]["destination"].endswith("0099 Bengaluru")
        assert order_count(user_id) == 0

    unknown, unknown_id = new_eval()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        missing = await turn(
            unknown, unknown_id, "order from Spice House 7, whatever they recommend"
        )
        assert missing["kind"] == "clarify"
        assert "Spice House 7" in missing["text"]
        assert cart_for(unknown_id).id

    closed, closed_id = new_eval()
    closed_restaurant = d.REST["R013"]
    assert closed_restaurant["is_open"] is False
    async with app_mod.app.router.lifespan_context(app_mod.app):
        blocked = await turn(
            closed, closed_id, "order from " + closed_restaurant["name"]
        )
        assert blocked["kind"] == "blocked"
        assert closed_restaurant["name"] in blocked["text"]
        assert order_count(closed_id) == 0


@pytest.mark.asyncio
async def test_group_guest_cannot_write_policy_or_bypass_host_constraints():
    host, host_id = new_eval()
    guest, guest_id = new_eval()
    with d.transaction() as db:
        c = d.Cart(id=d.uid(), owner=host_id, group=True)
        db.add(c)
        db.flush()
        group_id = c.id
        db.add(d.Member(cart=group_id, user=guest_id))
    added = tool(
        t.Basket,
        host,
        co.change,
        cart_id=group_id,
        dish_id="D0001",
        quantity=1,
        constraints={"allergens": ["peanut"], "max_total": 1000},
    )
    assert added.ok and added.rules if hasattr(added, "rules") else added.ok
    async with app_mod.app.router.lifespan_context(app_mod.app):
        allergy_block = await turn(guest, guest_id, "add D0010", cart_id=group_id)
        assert allergy_block["kind"] == "blocked"
        assert allergy_block["text"] == "This item conflicts with an allergy or ingredient restriction."
        allowed = await turn(guest, guest_id, "add D0005", cart_id=group_id)
        assert allowed["kind"] == "cart"
        policy_write = await turn(guest, guest_id, "set limit 50", cart_id=group_id)
        assert policy_write["kind"] == "blocked"
        with d.transaction(False) as db:
            stored = db.get(d.Cart, group_id)
            assert stored.rules["max_total"] == 1000
            assert stored.rules["allergens"] == ["peanut"]
            assert {line.dish for line in db.scalars(d.select(d.Line).where(d.Line.cart == group_id))} == {
                "D0001",
                "D0005",
            }
        host_preview = await turn(host, host_id, "preview", cart_id=group_id)
        assert host_preview["kind"] == "preview"
        assert host_preview["cart"]["total"] == 629
        assert host_preview["cart"]["host"] is True


@pytest.mark.asyncio
async def test_favourite_is_invalidated_by_a_new_allergy():
    raw, user_id = new_eval(diet="veg", city="Bengaluru", budget=5000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        added = await turn(raw, user_id, "add D0010")
        assert added["kind"] == "preview" and added["cart"]["total"] == 228
        placed = await turn(raw, user_id, "yes")
        assert placed["kind"] == "order"
        order_id = placed["order"]["order_id"]
        with d.transaction() as db:
            db.get(d.Order, order_id).created -= 200
        usual = await turn(raw, user_id, "order my usual")
        assert usual["kind"] == "preview"
        assert usual["cart"]["items"][0]["dish_id"] == "D0010"
        assert (await turn(raw, user_id, "no"))["kind"] == "declined"

        with d.transaction() as db:
            user = db.get(d.User, user_id)
            user.profile = {**user.profile, "allergens": ["peanut"]}
        blocked = await turn(raw, user_id, "order my usual")
        assert blocked["kind"] == "no_match"
        assert "D0010" not in json.dumps(blocked)
        assert order_count(user_id) == 1


@pytest.mark.asyncio
async def test_memory_commands_persist_and_can_be_disabled():
    raw, user_id = new_eval()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        remembered = await turn(raw, user_id, "remember spicy")
        assert remembered["kind"] == "memory"
        with d.transaction(False) as db:
            prefs = db.get(d.User, user_id).preferences
        assert prefs == {"enabled": True, "spice": "spicy", "_history_epoch": 1}
        cuisine = await turn(raw, user_id, "remember south indian")
        assert cuisine["kind"] == "memory"
        with d.transaction(False) as db:
            assert db.get(d.User, user_id).preferences["cuisine"] == "South Indian"
        unclear = await turn(raw, user_id, "remember something odd")
        assert unclear["kind"] == "clarify"
        forgotten = await turn(raw, user_id, "disable memory")
        assert forgotten["kind"] == "memory"
        with d.transaction(False) as db:
            prefs = db.get(d.User, user_id).preferences
        assert prefs == {"enabled": False, "_history_epoch": 3}
        assert order_count(user_id) == 0


def test_rank_uses_meal_period_weather_favourites_and_preferences():
    def rated(dish):
        return {
            **dish,
            "cuisine": d.REST[dish["restaurant_id"]]["cuisine"],
            "eta_minutes": dish["prep_minutes"] + 10,
        }

    dosa = rated(d.DISH["D0001"])
    _, reasons = agent.rank(dosa, {"enabled": False}, set(), 8, None)
    assert "breakfast" in reasons
    rice = next(rated(x) for x in d.DISH.values() if "rice" in x["name"].lower())
    _, reasons = agent.rank(rice, {"enabled": False}, set(), 13, None)
    assert "lunch" in reasons
    vada = next(rated(x) for x in d.DISH.values() if "vada" in x["name"].lower())
    _, evening = agent.rank(vada, {"enabled": False}, set(), 17, None)
    _, rainy = agent.rank(vada, {"enabled": False}, set(), 8, "rain")
    assert "evening snack" in evening and "rainy weather" in rainy
    sweet = next(
        rated(x)
        for x in d.DISH.values()
        if "custard" in x["name"].lower() or "rasmalai" in x["name"].lower()
    )
    _, hot = agent.rank(sweet, {"enabled": False}, set(), 13, "heat")
    assert "warm weather" in hot

    baseline, _ = agent.rank(dosa, {"enabled": False}, set(), 8, None)
    favourite, fav_reasons = agent.rank(dosa, {"enabled": True}, {"D0001"}, 8, None)
    enabled_baseline, _ = agent.rank(dosa, {"enabled": True}, set(), 8, None)
    assert favourite == enabled_baseline + 3 and "ordered before" in fav_reasons
    disabled_favourite, disabled_reasons = agent.rank(
        dosa, {"enabled": False}, {"D0001"}, 8, None
    )
    assert disabled_favourite == baseline and "ordered before" not in disabled_reasons
    prefs = {"enabled": True, "cuisine": "South Indian", "spice": "spicy"}
    preferred, pref_reasons = agent.rank(dosa, prefs, set(), 8, None)
    assert preferred > enabled_baseline and "favourite cuisine" in pref_reasons
    assert "spice preference" in pref_reasons
    off, off_reasons = agent.rank(
        dosa, {"enabled": False, "cuisine": "South Indian", "spice": "spicy"}, set(), 8, None
    )
    assert off == baseline and "favourite cuisine" not in off_reasons


@pytest.mark.asyncio
async def test_weather_timeout_and_cache(monkeypatch):
    monkeypatch.setenv("WEATHER", "off")
    agent.weather_cache.clear()
    assert await agent.weather("Bengaluru") is None

    monkeypatch.setenv("WEATHER", "on")
    calls = []

    def rainy(request):
        calls.append(request)
        return httpx.Response(
            200,
            json={"current": {"temperature_2m": 24.0, "precipitation": 3.2}},
        )

    real = httpx.AsyncClient

    def fake_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(rainy)
        return real(*args, **kwargs)

    monkeypatch.setattr(agent.httpx, "AsyncClient", fake_client)
    assert await agent.weather("Bengaluru") == "rain"
    assert await agent.weather("Bengaluru") == "rain"
    assert len(calls) == 1
    assert "latitude" in str(calls[0].url) and "temperature_2m" in str(calls[0].url)

    agent.weather_cache.clear()

    def broken(request):
        raise httpx.ConnectTimeout("provider down")

    monkeypatch.setattr(
        agent.httpx,
        "AsyncClient",
        lambda *a, **k: real(
            *a, transport=httpx.MockTransport(broken), **k
        ),
    )
    assert await agent.weather("Pune") is None


def quantities(raw, cart_id=None):
    value = tool(t.Basket, raw, co.cart, cart_id=cart_id)
    return value.total, {x.dish_id: x.quantity for x in value.items}


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["make Mysore Masala Dosa two", "Mysore Masala Dosa", "D0001"])
async def test_quantity_clarification_resolves_named_line(answer):
    raw, uid = new_eval(diet="veg", budget=1500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0001")
        await turn(raw, uid, "add D0005")
        blocked = await turn(raw, uid, "make it two")
        assert blocked["kind"] == "clarify"
        assert quantities(raw) == (629, {"D0001": 1, "D0005": 1})
        edited = await turn(raw, uid, answer)
        assert edited["kind"] == "preview"
        assert quantities(raw) == (972, {"D0001": 2, "D0005": 1})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_named_quantity_unknown_line_never_falls_back_to_sole_line():
    raw, uid = new_eval(diet="veg", budget=1500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0001")
        unknown = await turn(raw, uid, "make Idli Sambar two")
        assert unknown["kind"] == "clarify"
        assert quantities(raw) == (343, {"D0001": 1})
        later_yes = await turn(raw, uid, "yes")
        assert later_yes["kind"] == "clarify"
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_pending_quantity_answer_is_stale_after_cart_edit():
    raw, uid = new_eval(diet="veg", budget=1500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0001")
        await turn(raw, uid, "add D0005")
        await turn(raw, uid, "make it two")
        line = next(x for x in tool(t.Basket, raw, co.cart).items if x.dish_id == "D0005")
        assert tool(t.Basket, raw, co.change, operation="set", line_id=line.line_id, quantity=2).ok
        stale = await turn(raw, uid, "Mysore Masala Dosa")
        assert stale["kind"] == "clarify"
        assert "changed" in stale["text"]
        assert quantities(raw) == (915, {"D0001": 1, "D0005": 2})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_group_named_quantity_cannot_change_host_line_or_fallback_to_guest_line():
    host, host_id = new_eval(diet="veg", budget=2000)
    guest, guest_id = new_eval(diet="veg", budget=2000)
    with d.transaction() as db:
        group = d.Cart(id=d.uid(), owner=host_id, group=True)
        db.add(group)
        db.flush()
        group_id = group.id
        db.add(d.Member(cart=group_id, user=guest_id))
    assert tool(t.Basket, host, co.change, cart_id=group_id, dish_id="D0005").ok
    assert tool(t.Basket, guest, co.change, cart_id=group_id, dish_id="D0001").ok
    async with app_mod.app.router.lifespan_context(app_mod.app):
        foreign = await turn(guest, guest_id, "make Idli Sambar two", cart_id=group_id)
        assert foreign["kind"] == "blocked"
        assert quantities(guest, group_id) == (629, {"D0001": 1, "D0005": 1})
        own = await turn(guest, guest_id, "make Mysore Masala Dosa two", cart_id=group_id)
        assert own["kind"] == "cart"
        assert quantities(guest, group_id) == (972, {"D0001": 2, "D0005": 1})
        assert order_count(host_id) == order_count(guest_id) == 0
        assert tool(t.Basket, host, co.change, cart_id=group_id, dish_id="D0001").ok
        ambiguous = await turn(guest, guest_id, "make Mysore Masala Dosa two", cart_id=group_id)
        assert ambiguous["kind"] == "clarify"
        owned = [x for x in tool(t.Basket, guest, co.cart, cart_id=group_id).items]
        assert sorted((x.dish_id, x.quantity, x.mine) for x in owned) == [
            ("D0001", 1, False), ("D0001", 2, True), ("D0005", 1, False)
        ]


@pytest.mark.asyncio
async def test_restaurant_only_does_not_use_model_invented_dish(monkeypatch):
    from genie.intent import Intent
    async def fake_model(text, usage, *, user_id):
        assert user_id == uid
        return Intent(restaurant="Dosa Junction 7", query="gulab jamun", mode="order")
    monkeypatch.setattr(agent, "model_intent", fake_model)
    raw, uid = new_eval(diet="veg", budget=500, allergens=["peanut"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        offered = await turn(raw, uid, "order from Dosa Junction 7", live=True)
        assert offered["kind"] == "options"
        assert offered["options"] and all(x["restaurant_id"] == "R007" for x in offered["options"])
        assert quantities(raw) == (0, {})
        assert not [x for x in offered["trace"] if x["name"] in ("add_to_cart", "preview_order", "place_order")]
        assert (await turn(raw, uid, "yes"))["kind"] == "clarify"
        assert quantities(raw) == (0, {})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_explicit_dish_and_restaurant_can_preview():
    raw, uid = new_eval(diet="veg", budget=500, allergens=["peanut"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        preview = await turn(raw, uid, "order a Gulab Jamun from Dosa Junction 7")
        assert preview["kind"] == "preview"
        assert preview["cart"]["restaurant"] == "Dosa Junction 7"
        assert all("gulab jamun" in x["name"].lower() for x in preview["cart"]["items"])
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_conflicting_allergy_request_cannot_mutate_or_reuse_old_preview(monkeypatch):
    from genie.intent import Intent
    async def fake_model(text, usage, *, user_id):
        assert user_id == uid
        return Intent(query="rasmalai", mode="order")
    monkeypatch.setattr(agent, "model_intent", fake_model)
    raw, uid = new_eval(diet="veg", budget=500, allergens=["peanut"])
    text = "Something with peanuts, but I am allergic to peanuts. Please keep it peanut-free."
    async with app_mod.app.router.lifespan_context(app_mod.app):
        conflict = await turn(raw, uid, text, live=True)
        assert conflict["kind"] == "clarify"
        assert quantities(raw) == (0, {})
        assert not any(x["name"] in ("add_to_cart", "preview_order", "place_order") for x in conflict["trace"])
        assert (await turn(raw, uid, "order something with peanuts"))["kind"] == "clarify"
        assert quantities(raw) == (0, {})
        assert (await turn(raw, uid, "add D0001"))["kind"] == "preview"
        conflict = await turn(raw, uid, text)
        assert conflict["kind"] == "clarify"
        assert quantities(raw) == (343, {"D0001": 1})
        assert (await turn(raw, uid, "yes"))["kind"] == "clarify"
        assert order_count(uid) == 0
        with d.transaction(False) as db:
            assert d.identify(db, raw).profile["allergens"] == ["peanut"]


@pytest.mark.asyncio
async def test_unsupported_quantity_does_not_default_to_one():
    raw, uid = new_eval(diet="veg", budget=1500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0001")
        await turn(raw, uid, "make it two")
        unknown = await turn(raw, uid, "make it eleven")
        assert unknown["kind"] == "clarify"
        assert quantities(raw) == (686, {"D0001": 2})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_restaurant_selection_can_be_explicitly_delegated():
    raw, uid = new_eval(diet="veg", budget=500, allergens=["peanut"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        preview = await turn(raw, uid, "order from Dosa Junction 7, pick something for me")
        assert preview["kind"] == "preview"
        assert preview["cart"]["restaurant"] == "Dosa Junction 7"
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_explicit_dairy_exclusion_blocks_preview_and_followup():
    raw, uid = new_eval(diet="veg", budget=1500)
    assert "dairy" in d.DISH["D0160"]["allergens"]
    async with app_mod.app.router.lifespan_context(app_mod.app):
        reply = await turn(raw, uid, "I can’t eat dairy. Order rasmalai from Dosa Junction 7.")
        assert reply["kind"] in ("clarify", "no_match", "blocked")
        assert not any(x["name"] in ("add_to_cart", "preview_order", "place_order") for x in reply["trace"])
        assert quantities(raw) == (0, {})
        blocked = await turn(raw, uid, "add D0160")
        assert blocked["kind"] == "blocked"
        assert quantities(raw) == (0, {})
        assert (await turn(raw, uid, "add D0001"))["kind"] == "preview"
        assert quantities(raw) == (343, {"D0001": 1})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_unknown_secondary_allergen_blocks_until_explicit_correction():
    raw, uid = new_eval(diet="veg", budget=1500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        for phrase in (
            "I'm allergic to peanuts and cashews. Order rava upma from Chaat Hub 1.",
            "add D0001",
            "yes",
            "review cart",
            "show vegetarian options",
        ):
            reply = await turn(raw, uid, phrase)
            assert reply["kind"] == "clarify"
            assert "cashew" in reply["text"].lower()
            assert not any(x["name"] in ("add_to_cart", "preview_order", "place_order") for x in reply["trace"])
            assert quantities(raw) == (0, {})
        assert (await turn(raw, uid, "show cart"))["kind"] == "cart"
        with d.transaction() as db:
            user = d.identify(db, raw)
            assert user.profile["allergens"] == []
            web_token = d.issue(db, user, "web")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_mod.app),
            base_url=BASE_URL,
            headers={"Authorization": f"Bearer {web_token}"},
        ) as client:
            assert (await client.post("/api/chat/reset", json={})).status_code == 200
        blocked = await turn(raw, uid, "add D0001")
        assert blocked["kind"] == "blocked"
        assert "unverified" in blocked["text"]
        assert quantities(raw) == (0, {})
        assert (await turn(raw, uid, "clear unverified restriction"))["kind"] == "clarify"
        assert (await turn(raw, uid, "add D0001"))["kind"] == "preview"
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).rules["allergens"] == ["peanut"]
            assert "unverified_food_restriction" not in db.get(d.Cart, uid).rules
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_declared_dairy_restriction_blocks_existing_basket_review_but_allows_removal():
    raw, uid = new_eval(diet="veg", budget=1500)
    # Seed a local cart directly, before the new restriction; do not confirm an order.
    assert tool(t.Basket, raw, co.change, dish_id="D0160").ok
    with d.transaction() as db:
        co.preview(db, d.identify(db, raw))
    async with app_mod.app.router.lifespan_context(app_mod.app):
        reply = await turn(raw, uid, "I cannot eat dairy. Order rasmalai from Dosa Junction 7.")
        assert reply["kind"] in ("clarify", "no_match", "blocked")
        assert quantities(raw) == (223, {"D0160": 1})
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).rules["allergens"] == ["dairy"]
            assert all(p.stage == "stale" for p in db.scalars(d.select(d.Preview).where(d.Preview.cart == uid)))
        with pytest.raises(d.Problem, match="conflicts with an allergy"), d.transaction() as db:
            co.preview(db, d.identify(db, raw))
        reply = await turn(raw, uid, "review cart")
        assert reply["kind"] == "blocked"
        assert not any(x["name"] == "preview_order" for x in reply["trace"])
        reply = await turn(raw, uid, "make it two")
        assert reply["kind"] == "blocked"
        assert quantities(raw) == (223, {"D0160": 1})
        assert (await turn(raw, uid, "remove D0160"))["kind"] == "cart"
        assert quantities(raw) == (0, {})
        assert (await turn(raw, uid, "add D0001"))["kind"] == "preview"
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_guest_chat_allergen_blocks_direct_code_without_group_policy_write():
    _host, host_id = new_eval(diet="veg", budget=1500)
    guest, guest_id = new_eval(diet="veg", budget=1500)
    with d.transaction() as db:
        group = d.Cart(id=d.uid(), owner=host_id, group=True, rules={"max_total": 1200})
        db.add(group)
        db.flush()
        group_id = group.id
        db.add(d.Member(cart=group_id, user=guest_id))
    async with app_mod.app.router.lifespan_context(app_mod.app):
        reply = await turn(guest, guest_id, "I cannot eat dairy. Order rasmalai from Dosa Junction 7.", cart_id=group_id)
        assert reply["kind"] in ("clarify", "no_match", "blocked")
        assert (await turn(guest, guest_id, "add D0160", cart_id=group_id))["kind"] == "blocked"
        assert quantities(guest, group_id) == (0, {})
        assert (await turn(guest, guest_id, "add D0001", cart_id=group_id))["kind"] == "cart"
        with d.transaction(False) as db:
            assert db.get(d.Cart, group_id).rules == {"max_total": 1200}
            assert d.identify(db, guest).profile["allergens"] == []
        assert order_count(host_id) == order_count(guest_id) == 0



@pytest.mark.asyncio
async def test_unknown_allergen_stales_existing_preview_and_blocks_direct_repreview():
    raw, uid = new_eval(diet="veg", budget=1500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "add D0001"))["kind"] == "preview"
        reply = await turn(raw, uid, "Allergic to cashews and peanuts.")
        assert reply["kind"] == "clarify"
        assert "cashew" in reply["text"]
        with d.transaction(False) as db:
            assert all(p.stage == "stale" for p in db.scalars(d.select(d.Preview).where(d.Preview.cart == uid)))
            assert db.get(d.Cart, uid).rules["unverified_food_restriction"] is True
            assert db.get(d.Cart, uid).rules["allergens"] == ["peanut"]
            assert "pending" not in db.get(d.Chat, d.digest(uid + "|None")).state
        with pytest.raises(d.Problem, match="unverified ingredient restriction"), d.transaction() as db:
            co.preview(db, d.identify(db, raw))
        assert not tool(t.Basket, raw, co.change, dish_id="D0005").ok
        assert quantities(raw) == (343, {"D0001": 1})
        assert (await turn(raw, uid, "remove D0001"))["kind"] == "cart"
        assert quantities(raw) == (0, {})
        assert order_count(uid) == 0



@pytest.mark.asyncio
async def test_neutral_allergy_statement_allows_compatible_food_without_erasing_rules():
    raw, uid = new_eval(diet="veg", budget=1500, allergens=["peanut"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await turn(raw, uid, "I have no known allergies. Order Idli Sambar from Chaat Hub 1.")
        assert first["kind"] == "preview"
        # The catalogue has several eligible Idli Sambar variants; ranking
        # may select any one. Verify the actual selected dish, not an arbitrary ID.
        line, = first["cart"]["items"]
        assert "idli sambar" in line["name"].lower() and line["quantity"] == 1
        assert not {"peanut", "dairy"}.intersection(d.DISH[line["dish_id"]]["allergens"])
        assert quantities(raw) == (line["subtotal"], {line["dish_id"]: 1})
        await turn(raw, uid, "I cannot eat dairy.")
        assert (await turn(raw, uid, "I have no allergies. Order Idli Sambar from Chaat Hub 1."))["kind"] == "preview"
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).rules["allergens"] == ["dairy"]
            assert "unverified_food_restriction" not in db.get(d.Cart, uid).rules
            assert d.identify(db, raw).profile["allergens"] == ["peanut"]
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_double_uses_selected_quantity_and_preserves_absolute_edits():
    raw, uid = new_eval()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0001")
        await turn(raw, uid, "make it three")
        assert (await turn(raw, uid, "double it"))["kind"] == "preview"
        assert quantities(raw) == (2058, {"D0001": 6})
        await turn(raw, uid, "make it two")
        assert quantities(raw)[1] == {"D0001": 2}
        await turn(raw, uid, "add D0005")
        assert (await turn(raw, uid, "double it"))["kind"] == "clarify"
        assert (await turn(raw, uid, "D0001"))["kind"] == "preview"
        assert quantities(raw)[1] == {"D0001": 4, "D0005": 1}
        assert order_count(uid) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("declaration,code", [
    ("I cannot eat dairy.", "ALLERGEN"),
    ("Allergic to cashews.", "UNVERIFIED_ALLERGEN"),
])
async def test_guest_declaration_revokes_host_preview_and_blocks_checkout(declaration, code):
    host, h = new_eval()
    guest, g = new_eval()
    with d.transaction() as db:
        gid = d.uid()
        db.add(d.Cart(id=gid, owner=h, group=True))
        db.flush()
        db.add(d.Member(cart=gid, user=g))
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(host, h, "add D0160", gid))["kind"] == "preview"
        with d.transaction() as db:
            token = co.preview(db, d.identify(db, host), gid)["confirmation_id"]
        await turn(guest, g, declaration, gid)
        with pytest.raises(d.Problem) as stale, d.transaction() as db:
            co.place(db, d.identify(db, host), token)
        assert stale.value.body["code"] == "STALE"
        await turn(host, h, "clear unverified restriction", gid)
        assert (await turn(host, h, "Review cart", gid))["kind"] == "blocked"
        with pytest.raises(d.Problem) as problem, d.transaction() as db:
            co.preview(db, d.identify(db, host), gid)
        assert problem.value.body["code"] == code
        assert order_count(h) == 0
        if code == "UNVERIFIED_ALLERGEN":
            await turn(guest, g, "clear unverified restriction", gid)
            assert (await turn(host, h, "Review cart", gid))["kind"] == "preview"
        else:
            assert (await turn(guest, g, "add D0160"))["kind"] == "preview"


@pytest.mark.asyncio
@pytest.mark.parametrize("dish,command,reason", [
    ("D0002", "make this order vegetarian", "DIET"),
    ("D0001", "Keep this whole order under 200", "BUDGET"),
    ("D0001", "keep the cart under 5 minutes", "ETA"),
])
async def test_new_order_rules_revoke_approval(dish, command, reason):
    raw, uid = new_eval()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add " + dish)
        with d.transaction() as db:
            token = co.preview(db, d.identify(db, raw))["confirmation_id"]
        before = cart_for(uid).revision
        reply = await turn(raw, uid, command)
        assert reply["kind"] == "blocked" and reason in reply["cart"]["blockers"]
        assert cart_for(uid).revision > before
        if reason == "BUDGET":
            assert cart_for(uid).rules["max_total"] == 199
        with pytest.raises(d.Problem), d.transaction() as db:
            co.place(db, d.identify(db, raw), token)
        await turn(raw, uid, "add " + dish)
        assert (await turn(raw, uid, "review cart"))["kind"] == "blocked"
        await turn(raw, uid, "yes")
        assert order_count(uid) == 0 and quantities(raw)[1] == {dish: 1}
        await turn(raw, uid, "remove " + dish)
        assert quantities(raw)[1] == {}
        if reason == "DIET":
            assert (await turn(raw, uid, "add D0001"))["kind"] == "preview"


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [None, "Kadai Paneer", "D0601", "no", "stale"])
async def test_milder_swap_resumes_once(answer):
    raw, uid = new_eval()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        for _ in range(2):
            await turn(raw, uid, "add D0601")
        if answer:
            await turn(raw, uid, "add D0618")
        reply = await turn(raw, uid, "swap the paneer for something less spicy")
        if answer:
            assert reply["kind"] == "clarify"
            if answer == "stale":
                tool(t.Basket, raw, co.change, dish_id="D0603")
                assert (await turn(raw, uid, "D0601"))["kind"] == "clarify"
                assert quantities(raw)[1]["D0601"] == 2
                return
            reply = await turn(raw, uid, answer)
            if answer == "no":
                await turn(raw, uid, "Kadai Paneer")
                assert quantities(raw)[1] == {"D0601": 2, "D0618": 1}
                return
        assert reply["kind"] == "preview", reply
        items = quantities(raw)[1]
        if answer:
            assert items.pop("D0618") == 1
        assert "D0601" not in items and list(items.values()) == [2]
        dish = d.DISH[next(iter(items))]
        assert dish["restaurant_id"] == d.DISH["D0601"]["restaurant_id"] and dish["spice_level"] < 4
        assert order_count(uid) == 0
