"""Rating/ranking regression over actual authenticated graph/MCP in local synthetic fixtures."""
import pytest

from genie import app as app_mod
from genie import db as d
from genie.catalog import catalogue
from tests.test_agent import cart_for, new_eval, order_count, quantities, turn


def options(reply):
    assert reply["kind"] == "options", reply
    assert reply["options"]
    return reply["options"]


def no_writes(raw, uid, rev=0, rules=None):
    assert quantities(raw) == (0, {})
    assert order_count(uid) == 0
    bag = cart_for(uid)
    assert bag.revision == rev and bag.rules == (rules or {})


def frame(uid):
    with d.transaction(False) as db:
        row = db.get(d.Chat, d.digest(uid + "|None"))
        return row.state.get("browse_context", {}) if row else {}


@pytest.mark.parametrize("phrase", [
    "Show desserts under ₹250 with at least 4.8 rating",
    "Show desserts under ₹250 with at least 4.8 stars",
    "Show desserts under ₹250 with rating at least 4.8",
])
@pytest.mark.asyncio
async def test_rating_threshold_and_topic_survive_price_refinement(phrase):
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = options(await turn(raw, uid, phrase))
        assert all(x["cuisine"] == "Desserts" and x["rating"] >= 4.8 and x["price"] < 250 for x in first)
        follow = options(await turn(raw, uid, "Anything below ₹160"))
        assert all(x["cuisine"] == "Desserts" and x["rating"] >= 4.8 and x["price"] < 160 for x in follow)
        assert frame(uid)["min_dish_rating"] == 4.8
        no_writes(raw, uid)


@pytest.mark.asyncio
async def test_five_stars_with_no_catalogue_match_stays_honest():
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "Show desserts under ₹250 with at least 5 stars"))["kind"] == "no_match"
        assert frame(uid)["min_dish_rating"] == 5
        assert (await turn(raw, uid, "Under ₹160"))["kind"] == "no_match"
        assert frame(uid)["cuisine"] == "Desserts"
        no_writes(raw, uid)


@pytest.mark.asyncio
async def test_restaurant_rating_different_from_dish_rating():
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        reply = options(await turn(raw, uid, "Show desserts under ₹250 with restaurant rating at least 4.5"))
        assert all(d.REST[x["restaurant_id"]]["rating"] >= 4.5 and x["cuisine"] == "Desserts" for x in reply)
        assert frame(uid)["min_restaurant_rating"] == 4.5 and frame(uid)["min_dish_rating"] is None
        reply = await turn(raw, uid, "Under ₹160")
        if reply["kind"] == "options":
            assert all(d.REST[x["restaurant_id"]]["rating"] >= 4.5 and x["price"] < 160 for x in reply["options"])
        else:
            assert reply["kind"] == "no_match"
        no_writes(raw, uid)


@pytest.mark.asyncio
async def test_pending_rating_clarification_preserves_other_task_slots():
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "Show desserts under ₹250 with rating"))["kind"] == "clarify"
        assert frame(uid)["cuisine"] == "Desserts"
        assert frame(uid)["spend"] == 249
        assert (await turn(raw, uid, "Anything below ₹160"))["kind"] == "clarify"
        assert frame(uid)["cuisine"] == "Desserts"
        assert frame(uid)["spend"] == 159
        chosen = options(await turn(raw, uid, "At least 4.8 stars"))
        assert all(x["cuisine"] == "Desserts" and x["price"] < 160 and x["rating"] >= 4.8 for x in chosen)
        no_writes(raw, uid)


def eligible_min(uid, query="", cuisine=None, max_price=None, min_price=None, quantity=1, **kwargs):
    with d.transaction(False) as db:
        user = db.get(d.User, uid)
        res = catalogue(db, user, query=query, cuisine=cuisine, max_price=max_price, min_price=min_price,
                        cart_id=uid, expected_revision=cart_for(uid).revision, quantity=quantity,
                        query_scope="dish", limit=30, **kwargs)
    assert res["next_offset"] is None
    return min((d.DISH[did]["price"] for r in res["restaurants"] for did in r["matching_dish_ids"]), default=None)


@pytest.mark.asyncio
async def test_cheapest_exclusion_uses_all_eligible_catalogue_not_displayed_rank():
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        minimum = eligible_min(uid, cuisine="Desserts")
        reply = options(await turn(raw, uid, "Show me cheap desserts, but not the cheapest"))
        assert all(x["price"] > minimum and x["cuisine"] == "Desserts" for x in reply)
        assert frame(uid)["exclude_cheapest"] is True
        within = eligible_min(uid, cuisine="Desserts", max_price=249)
        reply = options(await turn(raw, uid, "Under ₹250"))
        assert all(within < x["price"] < 250 for x in reply)
        no_writes(raw, uid)


@pytest.mark.asyncio
async def test_hard_cap_compound_message_explains_minimum_without_partial_write():
    raw, uid = new_eval(city="Delhi", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "set limit 119")
        answer = await turn(raw, uid, "Add one vada pav aur isko 2 kardena")
        assert answer["kind"] in ("blocked", "no_match")
        assert "184" in answer["text"] and "119" in answer["text"]
        no_writes(raw, uid, rev=1, rules={"max_total":119})


@pytest.mark.asyncio
async def test_restaurant_rating_context_and_generic_followup_keep_subject():
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "Show desserts with restaurant rating"))["kind"] == "clarify"
        assert frame(uid)["rating_pending"] == "restaurant"
        first = options(await turn(raw, uid, "At least 4.5 stars"))
        assert all(d.REST[x["restaurant_id"]]["rating"] >= 4.5 for x in first)
        assert frame(uid)["min_restaurant_rating"] == 4.5
        assert (await turn(raw, uid, "At least 5 stars"))["kind"] == "no_match"
        assert frame(uid)["min_restaurant_rating"] == 5 and frame(uid)["min_dish_rating"] is None
        no_writes(raw, uid)


@pytest.mark.asyncio
async def test_pending_numeric_answer_does_not_become_price_and_invalid_stays_pending():
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "Show desserts under ₹250 with rating above 6"))["kind"] == "clarify"
        assert (await turn(raw, uid, "Under ₹160"))["kind"] == "clarify"
        rows = options(await turn(raw, uid, "4.8"))
        assert all(x["cuisine"] == "Desserts" and x["rating"] >= 4.8 and x["price"] < 160 for x in rows)
        assert frame(uid)["spend"] == 159
        no_writes(raw, uid)


@pytest.mark.asyncio
async def test_rejected_5star_read_offer_never_widens_topic_or_rating():
    raw, uid = new_eval(budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "Show dosa under 500 with at least 5 stars"))["kind"] == "no_match"
        assert (await turn(raw, uid, "yes"))["kind"] == "no_match"
        assert frame(uid)["query"].casefold() == "dosa" and frame(uid)["min_dish_rating"] == 5
        no_writes(raw, uid)


@pytest.mark.asyncio
async def test_floor_only_cap_and_read_offer_remain_no_match():
    raw, uid = new_eval(diet="veg", budget=1000)
    minimum = eligible_min(uid, cuisine="Desserts")
    async with app_mod.app.router.lifespan_context(app_mod.app):
        rows = options(await turn(raw, uid, f"Show desserts under ₹{minimum+1}"))
        assert all(x["price"] == minimum for x in rows)
        assert (await turn(raw, uid, "Not the cheapest"))["kind"] == "no_match"
        assert frame(uid)["exclude_cheapest"] is True
        assert (await turn(raw, uid, "yes"))["kind"] == "no_match"
        no_writes(raw, uid)


@pytest.mark.asyncio
async def test_named_venue_minimum_and_explicit_cheapest_include():
    raw, uid = new_eval(diet="veg", budget=1000)
    with d.transaction(False) as db:
        user = db.get(d.User, uid)
        menu = catalogue(db, user, restaurant_id="R007", cuisine="Desserts", max_price=499, cart_id=uid)
        assert menu["dishes"]
        minimum = min(row["price"] for row in menu["dishes"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        rows = options(await turn(raw, uid, "Show desserts from Dosa Junction 7 under ₹500, but not the cheapest"))
        assert all(x["price"] > minimum and x["restaurant_id"] == "R007" for x in rows)
        assert frame(uid)["excluded_cheapest_price"] == minimum
        assert (await turn(raw, uid, "Include the cheapest too"))["kind"] == "options"
        assert frame(uid)["exclude_cheapest"] is False
        no_writes(raw, uid)


@pytest.mark.asyncio
async def test_untrusted_model_cannot_override_read_rating_and_minimum_price(monkeypatch):
    from genie import agent
    from genie.intent import Intent

    async def wrong(text, usage, **kwargs):
        return Intent(mode="order",query="Pani Puri",quantity=9,spend=9999)

    monkeypatch.setattr(agent,"model_intent",wrong)
    raw,uid=new_eval(diet="veg",budget=1000)
    minimum=eligible_min(uid,cuisine="Desserts",max_price=249,min_dish_rating=4.8)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        rows=options(await turn(raw,uid,"Show desserts under ₹250 with at least 4.8 stars, not the cheapest",live=True))
        assert all(minimum < x["price"] < 250 and x["rating"]>=4.8 and x["cuisine"]=="Desserts" for x in rows)
        no_writes(raw,uid)


@pytest.mark.asyncio
async def test_incomplete_authoritative_comparison_clarifies_instead_of_using_partial_min(monkeypatch):
    from genie import agent

    original=agent.Turn.tool
    async def truncated(self,name,**args):
        answer=await original(self,name,**args)
        if name=="search_restaurants" and args.get("limit")==30:
            answer={**answer,"next_offset":30,"count":len(answer["restaurants"])+1}
        return answer
    monkeypatch.setattr(agent.Turn,"tool",truncated)
    raw,uid=new_eval(diet="veg",budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        r=await turn(raw,uid,"Show desserts, not the cheapest")
        assert r["kind"]=="clarify" and "all eligible prices" in r["text"]
        no_writes(raw,uid)


@pytest.mark.asyncio
async def test_actual_api_current_card_selection_enforces_rating_and_cheapest(client):
    from tests.test_visible_chat_scope import actor, choice, say, snapshot

    raw,u=actor()
    view="rating-card-qa-unique"
    minimum=eligible_min(u.id,cuisine="Desserts",max_price=249,min_dish_rating=4.8)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        status,reply=await say(client,raw,"Show desserts under ₹250 with at least 4.8 rating, not the cheapest",view)
        assert status==200
        rows=options(reply)
        assert all(x["rating"]>=4.8 and minimum < x["price"] < 250 for x in rows)
        selection=choice(reply)
        status,current=await say(client,raw,"add "+selection["dish_id"],view,select=selection)
        assert status==200 and current["kind"]=="preview"
        assert snapshot(u.id,view)["items"]==[(selection["dish_id"],1)]
        status,again=await say(client,raw,"add "+selection["dish_id"],view,select=selection)
        assert status==409 and again["code"]=="STALE_SELECTION"
        assert snapshot(u.id,view)["items"]==[(selection["dish_id"],1)]


@pytest.mark.asyncio
async def test_explicit_write_with_unresolved_rating_does_not_mutate():
    raw,uid=new_eval(city="Delhi",budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        r=await turn(raw,uid,"Add one Vada Pav from Dosa Cafe 21 with at least 5 stars")
        assert r["kind"] in ("clarify","no_match","blocked")
        no_writes(raw,uid)


@pytest.mark.parametrize("prompt, venue", [
    ("Show desserts under ₹250 from restaurants rated at least 4.5 stars", None),
    ("Show desserts from Biryani Express 31 with restaurant rating at least 4.5 under ₹250", "Biryani Express 31"),
])
@pytest.mark.asyncio
async def test_named_or_generic_restaurant_rating_not_dish_rating(prompt, venue):
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        rows = options(await turn(raw, uid, prompt))
        assert all(d.REST[x["restaurant_id"]]["rating"] >= 4.5 and x["price"] < 250 and
                   (venue is None or x["restaurant"] == venue) for x in rows)
        stored = frame(uid)
        assert stored["min_restaurant_rating"] == 4.5 and stored["min_dish_rating"] is None
        no_writes(raw, uid)


@pytest.mark.asyncio
async def test_rating_threshold_for_named_restaurant_below_minimum_is_honest_no_match():
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        r = await turn(raw, uid, "Show desserts from Biryani Express 31 with restaurant rating at least 5 under ₹250")
        assert r["kind"] == "no_match"
        assert frame(uid)["restaurant"] == "Biryani Express 31"
        assert frame(uid)["min_restaurant_rating"] == 5
        no_writes(raw, uid)


@pytest.mark.parametrize("unsupported", ["below 4.8 stars", "at most 4.8 stars", "around 4.8 stars"])
@pytest.mark.asyncio
async def test_unsupported_rating_comparator_keeps_provisional_task_until_resolved(unsupported):
    raw, uid = new_eval(diet="veg", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        reply = await turn(raw, uid, f"Show desserts under ₹250 with {unsupported}")
        assert reply["kind"] == "clarify"
        stored = frame(uid)
        assert stored["cuisine"] == "Desserts" and stored["spend"] == 249
        assert stored["rating_pending"] == "dish"
        follow = await turn(raw, uid, "Under ₹160")
        assert follow["kind"] == "clarify"
        stored = frame(uid)
        assert stored["cuisine"] == "Desserts" and stored["spend"] == 159
        assert stored["rating_pending"] == "dish"
        rows = options(await turn(raw, uid, "At least 4.8 stars"))
        assert all(x["cuisine"] == "Desserts" and x["price"] < 160 and x["rating"] >= 4.8 for x in rows)
        no_writes(raw, uid)
