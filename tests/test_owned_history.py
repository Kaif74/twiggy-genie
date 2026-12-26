"""Owned delivered history and scoped preference regression fixtures.

Historical orders are inserted as artificial database records; no confirmation
or order creation route is used. Each test asserts the seeded order count.
"""
import json

import pytest

from genie import agent
from genie import app as app_mod
from genie import commerce as co
from genie import db as d
from genie import tools as t
from genie.history_epoch import with_memory_epoch
from genie.intent import Intent
from tests.conftest import bearer
from tests.test_agent import new_eval, order_count, quantities, tool, turn
from tests.test_api_mcp import web_user


def seed(uid, dishes, *, age=200, cancelled=False, speed=1.0, cart_id=None):
    oid, key = d.uid(), d.uid()
    cid = cart_id or uid
    at = d.now() - age
    with d.transaction() as db:
        profile = db.get(d.User, uid).profile
        lines = []
        for item in dishes:
            did, mine, shared, qty = item if isinstance(item, tuple) else (item, True, False, 1)
            dish = d.DISH[did]
            lines.append({
                "line_id": d.uid(), "dish_id": did, "name": dish["name"], "quantity": qty,
                "unit_price": dish["price"], "subtotal": dish["price"] * qty,
                "mine": mine, "shared": shared, "veg_type": dish["veg_type"],
                "contributor": "Synthetic owner" if mine else "Synthetic other",
            })
        snap = {
            "cart_id": cid, "host": True, "group": bool(cart_id), "closed": False,
            "members": ["Synthetic owner"], "revision": 0, "items": lines,
            "total": sum(x["subtotal"] for x in lines), "eta_minutes": 30,
            "budget": profile["budget"], "blockers": [],
            "restaurant": d.REST[d.DISH[lines[0]["dish_id"]]["restaurant_id"]]["name"],
        }
        db.add(d.Preview(
            id=key, cart=cid, owner=uid, snapshot={"cart": snap, "address": profile["address"], "versions":{}},
            expires=at+300, stage="used",
        ))
        db.flush()
        db.add(d.Order(
            id=oid, owner=uid, checkout=key, snapshot=snap, created=at,
            cancelled=at+10 if cancelled else None, speed=speed,
        ))
    return oid


def ids(reply):
    return [x["id"] for x in reply.get("options", [])]


def prefs(uid):
    with d.transaction(False) as db:
        return db.get(d.User, uid).preferences


@pytest.mark.asyncio
async def test_unknown_history_venue_never_substitutes_or_orders(monkeypatch):
    async def wrong_model(text, usage, **kwargs):
        return Intent(mode="order", query="dosa", restaurant="Chaat Hub 1", quantity=9)
    monkeypatch.setattr(agent, "model_intent", wrong_model)
    raw, uid = new_eval(diet="veg", budget=1000)
    seed(uid, ["D0001"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        for phrase in ("My usual from Meghana’s?", "Order my usual from Meghana’s"):
            result = await turn(raw, uid, phrase, live=True)
            assert result["kind"] in ("clarify", "no_match"), result
            assert not ids(result) and quantities(raw) == (0,{})
            assert order_count(uid) == 1


@pytest.mark.asyncio
async def test_frequency_not_rating_or_recent_once_controls_usual():
    raw, uid = new_eval(diet="veg", budget=1000)
    for age in [900,800,700,600]:
        seed(uid, ["D0001"], age=age)
    seed(uid, ["D0007"], age=250)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result = await turn(raw, uid, "What do I usually order at Chaat Hub 1?")
        assert result["kind"]=="options" and ids(result)[0]=="D0001"
        assert set(ids(result)) <= {"D0001","D0007"}
        assert all("ordered before" in x["why"] for x in result["options"])
        assert quantities(raw)==(0,{}) and order_count(uid)==5


@pytest.mark.asyncio
async def test_last_order_exact_personal_multi_item_no_generic_or_partial_reorder():
    raw, uid = new_eval(diet="veg", budget=1500)
    seed(uid, ["D0010"], age=800)
    seed(uid, [("D0001",True,False,2),("D0007",True,False,1)], age=200)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result = await turn(raw, uid, "Show me the same items as my last order")
        assert result["kind"]=="options", result
        assert set(ids(result))=={"D0001","D0007"}
        assert "2 ×" in result["text"] and "Mysore Masala Dosa" in result["text"]
        answer = await turn(raw, uid, "Reorder my last order")
        assert answer["kind"]=="clarify", answer
        assert quantities(raw)==(0,{}) and order_count(uid)==2


@pytest.mark.asyncio
async def test_last_order_single_exact_reorder_uses_literal_previous_quantity():
    raw, uid = new_eval(diet="veg", budget=1500)
    seed(uid, [("D0001",True,False,2)])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await turn(raw, uid, "Reorder my last order")
        assert answer["kind"]=="preview",answer
        assert quantities(raw)==(686,{"D0001":2}) and order_count(uid)==1


@pytest.mark.asyncio
async def test_untried_and_exclude_last_distinct_from_usual():
    raw, uid = new_eval(diet="veg", budget=1000)
    seed(uid, ["D0001"], age=600)
    seed(uid, ["D0007"], age=200)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        new = await turn(raw, uid, "Suggest something unusual that I have not tried")
        assert new["kind"]=="options",new
        assert not (set(ids(new)) & {"D0001","D0007"})
        assert all("ordered before" not in x["why"] for x in new["options"])
        excluded = await turn(raw, uid, "My usual, but not the last item I ordered")
        assert ids(excluded)==["D0001"],excluded
        assert quantities(raw)==(0,{}) and order_count(uid)==2


@pytest.mark.asyncio
async def test_favourite_grounded_only_and_negative_venue_retained():
    raw, uid = new_eval(diet="veg", budget=1000)
    seed(uid, ["D0169"], age=200)
    seed(uid, ["D0769"], age=400)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        favourite = await turn(raw, uid, "What is my favourite?")
        assert ids(favourite)==["D0169"],favourite
        other = await turn(raw, uid, "Show my usual sweet but not from Dosa Junction 7")
        assert ids(other)==["D0769"],other
        assert quantities(raw)==(0,{}) and order_count(uid)==2


@pytest.mark.asyncio
async def test_cancelled_and_active_do_not_consume_delivered_lookback():
    raw, uid = new_eval(diet="veg", budget=1000)
    seed(uid, ["D0001"], age=5000)
    for age in range(1900,3100,100):
        seed(uid, ["D0007"], age=age, cancelled=True)
    seed(uid, ["D0010"], age=80)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result = await turn(raw, uid, "My usual?")
        assert ids(result)==["D0001"],result
        assert quantities(raw)==(0,{}) and order_count(uid)==14


@pytest.mark.asyncio
async def test_delivery_speed_and_status_filter():
    raw, uid = new_eval(diet="veg", budget=1200)
    seed(uid, ["D0001"], age=100, speed=2.0)
    seed(uid, ["D0007"], age=100, speed=1.0)
    seed(uid, ["D0010"], age=800, cancelled=True)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result = await turn(raw, uid, "Show my favourite")
        assert ids(result)==["D0001"],result
        assert quantities(raw)==(0,{}) and order_count(uid)==3


@pytest.mark.asyncio
async def test_history_mode_survives_read_only_refinement_and_generic_yes_cannot_broaden(monkeypatch):
    async def wrong_model(text, usage, **kwargs):
        return Intent(mode="order",query="Pani Puri",quantity=9,spend=9000)
    monkeypatch.setattr(agent,"model_intent",wrong_model)
    raw, uid = new_eval(diet="veg",budget=1000)
    seed(uid,["D0001"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert ids(await turn(raw,uid,"My usual?",live=True))==["D0001"]
        refined=await turn(raw,uid,"What about under ₹200?",live=True)
        assert refined["kind"] in ("no_match","clarify") and not ids(refined)
        again=await turn(raw,uid,"yes")
        assert again["kind"] in ("no_match","clarify") and not ids(again)
        assert quantities(raw)==(0,{}) and order_count(uid)==1


@pytest.mark.asyncio
async def test_preferences_scoped_forget_and_negation_do_not_erase_other_fields():
    raw, uid = new_eval()
    with d.transaction() as db:
        db.get(d.User,uid).preferences={"enabled":True,"cuisine":"Desserts","spice":"spicy"}
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw,uid,"Forget only my spice preference"))["kind"]=="memory"
        assert prefs(uid).get("spice","any")=="any"
        assert prefs(uid)["enabled"] is True and prefs(uid)["cuisine"]=="Desserts"
        assert (await turn(raw,uid,"Remember that I don't like spicy food"))["kind"]=="memory"
        assert prefs(uid)["spice"]=="mild" and prefs(uid)["cuisine"]=="Desserts"
        before=prefs(uid)
        assert (await turn(raw,uid,"Remember I don't like Chinese"))["kind"]=="clarify"
        assert prefs(uid)==before
        assert (await turn(raw,uid,"Forget only my cuisine preference"))["kind"]=="memory"
        assert prefs(uid).get("cuisine","")=="" and prefs(uid)["spice"]=="mild"
        assert prefs(uid)["enabled"] is True and order_count(uid)==0


@pytest.mark.asyncio
async def test_history_group_policy_and_actor_private_lines_only():
    host,hid=new_eval(diet="veg",budget=1200)
    guest,gid=new_eval(diet="veg",allergens=["dairy"],budget=1200)
    outsider,oid=new_eval(diet="veg",budget=1200)
    with d.transaction() as db:
        group=d.Cart(id=d.uid(),owner=hid,group=True)
        db.add(group);db.flush();cid=group.id
        db.add(d.Member(cart=cid,user=gid))
    seed(hid,[("D0169",True,False,1),("D0007",False,False,1),("D0005",True,True,1)],cart_id=cid)
    seed(gid,["D0001"],age=200)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        hosted=await turn(host,hid,"Show my usual",cid)
        assert hosted["kind"] in ("no_match","clarify","blocked") and not ids(hosted)
        assert ids(await turn(guest,gid,"My usual?",cid))==["D0001"]
        no=await turn(outsider,oid,"My usual?")
        assert no["kind"]=="clarify" and not ids(no)
        assert quantities(host,cid)==(0,{}) and order_count(hid)==order_count(gid)==1 and order_count(oid)==0


@pytest.mark.asyncio
async def test_optout_midstream_no_history_fact_or_prior_option_selection():
    raw,uid=new_eval(diet="veg",budget=1000)
    seed(uid,["D0001"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert ids(await turn(raw,uid,"My usual?"))==["D0001"]
        assert (await turn(raw,uid,"disable memory"))["kind"]=="memory"
        assert (await turn(raw,uid,"add it"))["kind"]=="clarify"
        response=await turn(raw,uid,"My usual?")
        assert response["kind"]=="clarify" and not ids(response)
        generic=await turn(raw,uid,"Show dosa")
        assert generic["kind"]=="options" and all("ordered before" not in x["why"] for x in generic["options"])
        assert prefs(uid)=={"enabled":False,"_history_epoch":1} and quantities(raw)==(0,{}) and order_count(uid)==1

@pytest.mark.asyncio
async def test_last_at_requested_venue_is_last_delivered_there_not_global():
    raw,uid=new_eval(diet="veg",budget=1500)
    seed(uid,["D0001"],age=700)
    seed(uid,["D0007"],age=500)
    seed(uid,["D0769"],age=200)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        latest=await turn(raw,uid,"Show me what I ordered last time at Chaat Hub 1")
        assert ids(latest)==["D0007"],latest
        assert order_count(uid)==3 and quantities(raw)==(0,{})
        known=await turn(raw,uid,"My usual from R001?")
        assert set(ids(known))=={"D0001","D0007"}
        absent=await turn(raw,uid,"My usual from Meghana's?")
        assert absent["kind"]=="clarify" and not ids(absent)


@pytest.mark.asyncio
async def test_order_frequency_counts_orders_not_quantities_and_stable_ties():
    raw,uid=new_eval(diet="veg",budget=5000)
    a=seed(uid,[("D0001",True,False,10)],age=600)
    b=seed(uid,["D0007"],age=300)
    c=seed(uid,["D0007"],age=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result=await turn(raw,uid,"Show my usual from Chaat Hub 1")
        assert ids(result)[0]=="D0007",result
        # Equal count and exact same timestamps have a stable catalogue-ID tie.
        with d.transaction() as db:
            db.get(d.Order,c).cancelled=d.now()-150
            db.get(d.Order,b).created=db.get(d.Order,a).created
        result=await turn(raw,uid,"My usual?")
        assert ids(result)==["D0001","D0007"],result
        order=await turn(raw,uid,"Order my usual")
        assert order["kind"]=="clarify" and quantities(raw)==(0,{})
        assert order_count(uid)==3


@pytest.mark.asyncio
async def test_history_outside_bounded_window_disclosed_not_used_as_favourite():
    raw,uid=new_eval(diet="veg",budget=1000)
    seed(uid,["D0001"],age=91*86400)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result=await turn(raw,uid,"What is my favourite?")
        assert result["kind"]=="clarify" and "90 days" in result["text"]
        assert not ids(result) and quantities(raw)==(0,{}) and order_count(uid)==1


@pytest.mark.asyncio
async def test_history_current_budget_city_and_profile_respected_not_substituted():
    raw,uid=new_eval(diet="veg",budget=200)
    seed(uid,["D0001"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer=await turn(raw,uid,"My usual?")
        assert answer["kind"]=="no_match" and quantities(raw)==(0,{})
        with d.transaction() as db:
            user=db.get(d.User,uid)
            user.profile={**user.profile,"city":"Delhi","budget":1500}
        answer=await turn(raw,uid,"My usual?")
        assert answer["kind"] in ("no_match","clarify") and not ids(answer)
        assert quantities(raw)==(0,{}) and order_count(uid)==1


@pytest.mark.asyncio
async def test_history_explicit_new_search_not_pinned_to_previous_history():
    raw,uid=new_eval(diet="veg",budget=1200)
    seed(uid,["D0169"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert ids(await turn(raw,uid,"My usual?"))==["D0169"]
        new=await turn(raw,uid,"Show dosa")
        assert new["kind"]=="options" and all("dosa" in x["name"].casefold() for x in new["options"])
        assert "D0169" not in ids(new)
        assert quantities(raw)==(0,{}) and order_count(uid)==1


@pytest.mark.asyncio
async def test_history_query_and_reply_never_send_order_snapshot_to_model(monkeypatch):
    called=[]
    async def reject_history_model(text,usage,**kwargs):
        called.append(kwargs)
        raise AssertionError("Historical retrieval must stay local")
    monkeypatch.setattr(agent,"model_intent",reject_history_model)
    raw,uid=new_eval(diet="veg",budget=1200)
    seed(uid,["D0169"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result=await turn(raw,uid,"My usual from Dosa Junction 7?",live=True)
        assert ids(result)==["D0169"]
        narrowed=await turn(raw,uid,"What about under 100?",live=True)
        assert narrowed["kind"]=="no_match" and not ids(narrowed)
        assert not called and order_count(uid)==1 and quantities(raw)==(0,{})


@pytest.mark.asyncio
async def test_optout_during_history_discovery_prevents_disclosure(monkeypatch):
    raw,uid=new_eval(diet="veg",budget=1000)
    seed(uid,["D0001"])
    original=agent.Turn.tool
    async def optout_after_menu(self,name,**args):
        answer=await original(self,name,**args)
        if name=="get_menu":
            with d.transaction() as db:
                db.get(d.User,uid).preferences={"enabled":False}
        return answer
    monkeypatch.setattr(agent.Turn,"tool",optout_after_menu)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer=await turn(raw,uid,"My usual?")
        assert answer["kind"]=="clarify" and not ids(answer)
        assert ("off" in answer["text"] or "memory changed" in answer["text"]) and quantities(raw)==(0,{}) and order_count(uid)==1


@pytest.mark.asyncio
async def test_runtime_restaurant_reopen_and_close_revalidated_for_history():
    raw,uid=new_eval(diet="veg",budget=1000)
    seed(uid,["D0301"])
    with d.transaction() as db:
        restaurant=db.get(d.Restaurant,"R013")
        assert not restaurant.is_open
        restaurant.is_open=True
    try:
        async with app_mod.app.router.lifespan_context(app_mod.app):
            answer=await turn(raw,uid,"My usual from Spice Junction 13?")
            assert ids(answer)==["D0301"],answer
            with d.transaction() as db:
                db.get(d.Restaurant,"R013").is_open=False
            answer=await turn(raw,uid,"Order my usual from Spice Junction 13")
            assert answer["kind"] in ("blocked","no_match","clarify"),answer
            assert quantities(raw)==(0,{}) and order_count(uid)==1
    finally:
        with d.transaction() as db:
            db.get(d.Restaurant,"R013").is_open=False


@pytest.mark.asyncio
async def test_current_profile_allergy_and_diet_hold_exact_history():
    raw,uid=new_eval(diet="veg",allergens=["peanut"],budget=1000)
    seed(uid,["D0010"])
    seed(uid,["D0002"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        for prompt in ("My usual?","Order my usual"):
            reply=await turn(raw,uid,prompt)
            assert reply["kind"]=="no_match" and not ids(reply)
        assert quantities(raw)==(0,{}) and order_count(uid)==2


@pytest.mark.asyncio
async def test_scoped_memory_commands_do_not_mutate_history_or_host_preferences():
    _host,hid=new_eval()
    guest,gid=new_eval()
    with d.transaction() as db:
        db.get(d.User,hid).preferences={"enabled":True,"cuisine":"Desserts","spice":"mild"}
        db.get(d.User,gid).preferences={"enabled":True,"cuisine":"Chinese","spice":"spicy"}
        group=d.Cart(id=d.uid(),owner=hid,group=True)
        db.add(group);db.flush();cid=group.id
        db.add(d.Member(cart=cid,user=gid))
    seed(gid,["D0001"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(guest,gid,"Forget only my spice preference",cid))["kind"]=="memory"
        assert prefs(gid)=={"enabled":True,"cuisine":"Chinese","_history_epoch":1}
        assert prefs(hid)=={"enabled":True,"cuisine":"Desserts","spice":"mild"}
        before=prefs(gid)
        assert (await turn(guest,gid,"Remember spicy and South Indian",cid))["kind"]=="clarify"
        assert (await turn(guest,gid,"Forget spice and cuisine",cid))["kind"]=="clarify"
        assert prefs(gid)==before
        assert order_count(gid)==1 and order_count(hid)==0 and quantities(guest,cid)==(0,{})


@pytest.mark.asyncio
async def test_hypothetical_or_contradictory_history_never_writes():
    raw,uid=new_eval(diet="veg",budget=1000)
    seed(uid,["D0001"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        for phrase in (
            "If I said reorder my last order", "My usual and something I have not tried",
            "My usual from Chaat Hub 1 but not from Chaat Hub 1",
            "Order my usual from Meghana's",
        ):
            answer=await turn(raw,uid,phrase)
            assert answer["kind"] in ("options","clarify","no_match"),answer
            assert quantities(raw)==(0,{}) and order_count(uid)==1


@pytest.mark.asyncio
async def test_sparse_historical_snapshot_counts_membership_but_not_reorder_quantity():
    raw,uid=new_eval(diet="veg",budget=1000)
    oid=seed(uid,["D0001"])
    with d.transaction() as db:
        order=db.get(d.Order,oid)
        item={**order.snapshot["items"][0]}
        item.pop("quantity")
        order.snapshot={**order.snapshot,"items":[item]}
    async with app_mod.app.router.lifespan_context(app_mod.app):
        result=await turn(raw,uid,"My usual?")
        assert ids(result)==["D0001"],result
        replay=await turn(raw,uid,"Reorder my last order")
        assert replay["kind"]=="clarify" and quantities(raw)==(0,{})
        assert order_count(uid)==1


@pytest.mark.parametrize("phrase", ["My usual but not dosa", "My usual, except D0001"])
@pytest.mark.asyncio
async def test_history_explicit_negative_dish_not_misread_as_positive(phrase):
    raw,uid=new_eval(diet="veg",budget=1000)
    seed(uid,["D0001"],age=500)
    seed(uid,["D0007"],age=200)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        reply=await turn(raw,uid,phrase)
        assert ids(reply)==["D0007"],reply
        assert quantities(raw)==(0,{}) and order_count(uid)==2


async def api_turn(client, raw, prompt, rid, cart_id=None, *, view_id=None, selection=None):
    body={"text":prompt,"request_id":rid}
    if cart_id:
        body["cart_id"]=cart_id
    if view_id:
        body["view_id"]=view_id
    if selection is not None:
        body["selection"]=selection
    response=await client.post("/api/chat",headers=bearer(raw),json=body)
    if response.status_code!=200:
        return response,None
    rows=[json.loads(line) for line in response.text.splitlines() if line.strip()]
    return response,next((row["done"] for row in rows if "done" in row),None)


@pytest.mark.asyncio
async def test_direct_patch_optout_then_reenable_cannot_revive_cached_or_displayed_history(client):
    raw,_=web_user(diet="veg",budget=1500)
    with d.transaction(False) as db:
        uid=d.identify(db,raw).id
    seed(uid,["D0001"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _,shown=await api_turn(client,raw,"My usual?","history-epoch-original")
        assert ids(shown)==["D0001"]
        p=await client.patch("/api/me",headers=bearer(raw),json={"preferences":{"enabled":False}})
        assert p.status_code==200 and p.json()["preferences"]["enabled"] is False
        assert "_history_epoch" not in p.json()["preferences"]
        stale,_=await api_turn(client,raw,"My usual?","history-epoch-original")
        assert stale.status_code==409,stale.text
        p=await client.patch("/api/me",headers=bearer(raw),json={"preferences":{"enabled":True}})
        assert p.status_code==200 and "_history_epoch" not in p.json()["preferences"]
        assert prefs(uid)["_history_epoch"]==2
        stale,_=await api_turn(client,raw,"My usual?","history-epoch-original")
        assert stale.status_code==409,stale.text
        _,answer=await api_turn(client,raw,"add it","history-epoch-stale")
        assert answer["kind"]=="clarify",answer
        assert quantities(raw)==(0,{}) and order_count(uid)==1
        # A fresh, deliberate exact add is not a history-derived reference.
        _,fresh=await api_turn(client,raw,"add D0001","history-epoch-fresh")
        assert fresh["kind"]=="preview" and quantities(raw)==(343,{"D0001":1})
        assert order_count(uid)==1


@pytest.mark.asyncio
async def test_optout_invalidates_history_derived_pending_quote_not_fresh_review(client):
    raw,_=web_user(diet="veg",budget=1500)
    with d.transaction(False) as db:
        uid=d.identify(db,raw).id
    seed(uid,["D0001"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _,answer=await api_turn(client,raw,"Order my usual","history-pending-order")
        assert answer["kind"]=="preview"
        with d.transaction(False) as db:
            chat=db.scalar(d.select(d.Chat).where(d.Chat.owner==uid))
            token=chat.state["pending"]["confirmation_id"]
            assert db.get(d.Preview,d.digest(token)).stage=="first"
        p=await client.patch("/api/me",headers=bearer(raw),json={"preferences":{"enabled":False}})
        assert p.status_code==200
        _,answer=await api_turn(client,raw,"yes","history-pending-yes")
        assert answer["kind"]=="clarify" and order_count(uid)==1
        with d.transaction(False) as db:
            assert db.get(d.Preview,d.digest(token)).stage=="stale"
        stale=tool(t.Receipt,raw,co.place,confirmation_id=token)
        assert not stale.ok and stale.code=="STALE"
        assert quantities(raw)==(343,{"D0001":1})
        _,review=await api_turn(client,raw,"review cart","history-pending-fresh-review")
        assert review["kind"]=="preview" and order_count(uid)==1


@pytest.mark.asyncio
async def test_optout_concurrent_with_fenced_history_edit_never_mutates(monkeypatch):
    raw,uid=new_eval(diet="veg",budget=1500)
    seed(uid,["D0001"])
    original=agent.Turn.tool
    async def optout_before_write(self,name,**args):
        if name=="add_to_cart":
            with d.transaction() as db:
                user=db.get(d.User,uid)
                user.preferences=with_memory_epoch(user.preferences,{"enabled":False})
                # Re-enable immediately; old epoch must remain invalid.
                user.preferences=with_memory_epoch(user.preferences,{"enabled":True})
        return await original(self,name,**args)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert ids(await turn(raw,uid,"My usual?"))==["D0001"]
        monkeypatch.setattr(agent.Turn,"tool",optout_before_write)
        try:
            answer=await turn(raw,uid,"add it")
            assert answer["kind"] in ("clarify","blocked"),answer
        except d.Problem as exc:
            assert exc.body["code"] in {"CHAT_STALE","CHAT_RECOVERY_REQUIRED"}
        assert quantities(raw)==(0,{}) and order_count(uid)==1
        assert prefs(uid)["_history_epoch"]==2


@pytest.mark.asyncio
async def test_personalized_group_result_optout_does_not_change_another_members_memory(client):
    host,_=web_user(diet="veg",budget=1500)
    guest,_=web_user(diet="veg",budget=1500)
    with d.transaction() as db:
        hid=d.identify(db,host).id
        gid=d.identify(db,guest).id
        group=d.Cart(id=d.uid(),owner=hid,group=True)
        db.add(group);db.flush();cid=group.id
        db.add(d.Member(cart=cid,user=gid))
    seed(hid,["D0001"])
    seed(gid,["D0007"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _,h=await api_turn(client,host,"My usual?","history-host-options",cid)
        _,g=await api_turn(client,guest,"My usual?","history-guest-options",cid)
        assert ids(h)==["D0001"] and ids(g)==["D0007"]
        p=await client.patch("/api/me",headers=bearer(host),json={"preferences":{"enabled":False}})
        assert p.status_code==200
        _,answer=await api_turn(client,host,"add it","history-host-stale",cid)
        assert answer["kind"]=="clarify" and quantities(host,cid)==(0,{})
        _,answer=await api_turn(client,guest,"add it","history-guest-fresh",cid)
        assert answer["kind"]=="cart" and quantities(guest,cid)==(286,{"D0007":1})
        assert order_count(hid)==order_count(gid)==1


@pytest.mark.asyncio
async def test_disabled_memory_ignores_all_stored_ranking_preferences_and_order_history():
    prompts = ["Show me dishes under 500", "Show something to eat under 500", "Show dinner under 500"]
    outcomes = {}
    async with app_mod.app.router.lifespan_context(app_mod.app):
        for cuisine, spice in [("", "any"), ("Chinese", "spicy"), ("Desserts", "mild"),
                               ("South Indian", "spicy"), ("North Indian", "mild")]:
            raw, uid = new_eval(diet="veg", budget=1000)
            with d.transaction() as db:
                db.get(d.User, uid).preferences = {"enabled": False, "cuisine": cuisine, "spice": spice}
            seed(uid, ["D0001"])
            for prompt in prompts:
                answer = await turn(raw, uid, prompt)
                assert answer["kind"] == "options", answer
                outcomes[cuisine, prompt] = ids(answer)
                assert not any(set(item["why"]) & {"ordered before", "favourite cuisine", "spice preference"}
                               for item in answer["options"])
                assert quantities(raw) == (0, {}) and order_count(uid) == 1
                with d.transaction(False) as db:
                    chat = db.scalar(d.select(d.Chat).where(d.Chat.owner == uid))
                    assert "personalization_epoch" not in chat.state.get("result_set", {})
                    assert "reply_personalization_epoch" not in chat.state
        for prompt in prompts:
            assert all(outcomes[cuisine, prompt] == outcomes["", prompt]
                       for cuisine in ("Chinese", "Desserts", "South Indian", "North Indian")), outcomes


@pytest.mark.asyncio
async def test_scoped_preference_change_expires_cached_choices_and_pending_without_erasing_cart(client):
    raw, _ = web_user(diet="veg", budget=1500)
    with d.transaction() as db:
        uid = d.identify(db, raw).id
        db.get(d.User, uid).preferences = {"enabled": True, "cuisine": "Desserts", "spice": "mild"}
    seed(uid, ["D0001"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, shown = await api_turn(client, raw, "My usual?", "history-forget-original")
        assert ids(shown) == ["D0001"]
        patch = {"preferences": {"enabled": True, "cuisine": "Desserts", "spice": "any"}}
        p = await client.patch("/api/me", headers=bearer(raw), json=patch)
        assert p.status_code == 200 and p.json()["preferences"] == patch["preferences"]
        assert prefs(uid)["_history_epoch"] == 1
        p = await client.patch("/api/me", headers=bearer(raw), json=patch)
        assert p.status_code == 200 and prefs(uid)["_history_epoch"] == 1
        stale, _ = await api_turn(client, raw, "My usual?", "history-forget-original")
        assert stale.status_code == 409
        _, stale = await api_turn(client, raw, "add it", "history-forget-choice")
        assert stale["kind"] == "clarify" and quantities(raw) == (0, {})
        _, preview = await api_turn(client, raw, "Order my usual", "history-forget-preview")
        assert preview["kind"] == "preview" and quantities(raw) == (343, {"D0001": 1})
        with d.transaction(False) as db:
            chat = db.scalar(d.select(d.Chat).where(d.Chat.owner == uid))
            token = chat.state["pending"]["confirmation_id"]
        p = await client.patch("/api/me", headers=bearer(raw), json={"preferences": {"enabled": True, "cuisine": "", "spice": "any"}})
        assert p.status_code == 200 and prefs(uid)["_history_epoch"] == 2
        _, stale = await api_turn(client, raw, "yes", "history-forget-old-quote")
        assert stale["kind"] == "clarify" and quantities(raw) == (343, {"D0001": 1})
        with d.transaction(False) as db:
            assert db.get(d.Preview, d.digest(token)).stage == "stale"
        assert order_count(uid) == 1
        _, review = await api_turn(client, raw, "review cart", "history-forget-fresh-review")
        assert review["kind"] == "preview" and order_count(uid) == 1


def test_memory_epoch_counts_effective_transitions_only():
    assert with_memory_epoch({"enabled": True}, {"enabled": True, "cuisine": "", "spice": "any"}).get("_history_epoch", 0) == 0
    hidden = with_memory_epoch({"enabled": False, "cuisine": "Chinese", "_history_epoch": 2},
                               {"enabled": False, "cuisine": "Desserts", "spice": "spicy"})
    assert hidden["_history_epoch"] == 2
    assert with_memory_epoch(hidden, {"enabled": True, "cuisine": "Desserts"})["_history_epoch"] == 3


@pytest.mark.asyncio
async def test_personalized_reply_context_not_sent_after_off_on_or_scoped_forget(monkeypatch):
    raw, uid = new_eval(diet="veg", budget=1000)
    seed(uid, ["D0001"])
    calls = []

    async def fake_intent(text, usage, **kwargs):
        return Intent(mode="search")

    async def fake_reply(answer, usage, context, previous, user_id):
        calls.append(previous)
        return context

    monkeypatch.setattr(agent, "model_intent", fake_intent)
    monkeypatch.setattr(agent.replies, "enabled", lambda: True)
    monkeypatch.setattr(agent.replies, "contextualize", fake_reply)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "Show me dishes under 500", live=True))["kind"] == "options"
        assert calls == [None]
        assert (await turn(raw, uid, "Show me dishes under 400", live=True))["kind"] == "options"
        assert calls[-1] is not None
        with d.transaction() as db:
            u = db.get(d.User, uid)
            u.preferences = with_memory_epoch(u.preferences, {"enabled": False})
            u.preferences = with_memory_epoch(u.preferences, {"enabled": True})
        assert (await turn(raw, uid, "Show me dishes under 300", live=True))["kind"] == "options"
        assert calls[-1] is None
        with d.transaction() as db:
            u = db.get(d.User, uid)
            u.preferences = with_memory_epoch(u.preferences, {"enabled": True, "cuisine": "Chinese"})
        assert (await turn(raw, uid, "Show me dishes under 250", live=True))["kind"] == "options"
        assert calls[-1] is None
        assert quantities(raw) == (0, {}) and order_count(uid) == 1


@pytest.mark.asyncio
async def test_result_token_off_on_rejected_across_views_and_explicit_menu_id_valid(client):
    raw, _ = web_user(diet="veg", budget=1500)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    seed(uid, ["D0001"])
    va, vb = "history-view-a-1234", "history-view-b-5678"
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, shown = await api_turn(client, raw, "My usual?", "history-card-in-a", view_id=va)
        selection = {"dish_id": "D0001", "shared": False, "result_set_id": shown["result_set"]["id"]}
        assert "personalization_epoch" not in shown["result_set"]
        for enabled in (False, True):
            p = await client.patch("/api/me", headers=bearer(raw), json={"preferences": {"enabled": enabled}})
            assert p.status_code == 200
        for view, request in ((va, "stale-own"), (vb, "stale-cross")):
            response, _ = await api_turn(client, raw, "add D0001", request, view_id=view, selection=selection)
            assert response.status_code == 409 and response.json()["code"] == "STALE_SELECTION", response.text
        assert quantities(raw) == (0, {}) and order_count(uid) == 1
        _, fresh = await api_turn(client, raw, "add D0001", "fresh-typed-menu-id", view_id=va,
                                  selection={"dish_id": "D0001", "shared": False, "result_set_id": None})
        assert fresh["kind"] == "preview" and quantities(raw) == (343, {"D0001": 1})
        with d.transaction(False) as db:
            chat = db.get(d.Chat, agent.replay.scope_key(uid, uid, va))
            token = chat.state["pending"]["confirmation_id"]
            assert "_chat_history_epoch" not in db.get(d.Preview, d.digest(token)).snapshot
        assert order_count(uid) == 1


@pytest.mark.asyncio
async def test_direct_stale_chat_quote_rejected_before_next_chat_after_memory_change(client):
    raw, _ = web_user(diet="veg", budget=1500)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    seed(uid, ["D0001"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, answer = await api_turn(client, raw, "Order my usual", "history-raw-quote")
        assert answer["kind"] == "preview" and "_chat_history_epoch" not in answer["cart"]
        with d.transaction(False) as db:
            chat = db.get(d.Chat, agent.replay.scope_key(uid, uid))
            token = chat.state["pending"]["confirmation_id"]
            assert db.get(d.Preview, d.digest(token)).snapshot["_chat_history_epoch"] == {"actor": uid, "epoch": 0}
        for enabled in (False, True):
            p = await client.patch("/api/me", headers=bearer(raw), json={"preferences": {"enabled": enabled}})
            assert p.status_code == 200
        stale = tool(t.Receipt, raw, co.place, confirmation_id=token)
        assert not stale.ok and stale.code == "STALE"
        assert quantities(raw) == (343, {"D0001": 1}) and order_count(uid) == 1
        _, answer = await api_turn(client, raw, "Review cart", "fresh-unrelated-review")
        assert answer["kind"] == "preview"
        with d.transaction(False) as db:
            chat = db.get(d.Chat, agent.replay.scope_key(uid, uid))
            fresh = db.get(d.Preview, d.digest(chat.state["pending"]["confirmation_id"]))
            assert "_chat_history_epoch" not in fresh.snapshot and fresh.stage == "first"
        assert order_count(uid) == 1


@pytest.mark.asyncio
async def test_chat_derived_budget_challenge_cannot_be_redeemed_after_optout(client):
    raw, _ = web_user(diet="veg", budget=50)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    seed(uid, ["D0001"])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, shown = await api_turn(client, raw, "Show dishes at Chaat Hub 1", "personalized-budget-browse")
        assert shown["kind"] == "options" and "D0001" in ids(shown), shown
        _, answer = await api_turn(client, raw, "add D0001", "personalized-budget-choose",
            selection={"dish_id": "D0001", "shared": False, "result_set_id": shown["result_set"]["id"]})
        assert answer["kind"] == "budget", answer
        with d.transaction(False) as db:
            chat = db.get(d.Chat, agent.replay.scope_key(uid, uid))
            args = {k: v for k, v in chat.state["pending"]["args"].items() if v is not None}
            challenge = db.get(d.Cart, uid).challenge
            assert challenge["_chat_history_epoch"] == {"actor": uid, "epoch": 0}
        p = await client.patch("/api/me", headers=bearer(raw), json={"preferences": {"enabled": False}})
        assert p.status_code == 200
        old = tool(t.Basket, raw, co.change, **args)
        assert not old.ok and old.code == "STALE"
        assert quantities(raw) == (0, {}) and order_count(uid) == 1
        _, answer = await api_turn(client, raw, "yes", "stale-chat-budget-yes")
        assert answer["kind"] == "clarify"
        with d.transaction(False) as db:
            assert db.get(d.Cart, uid).challenge == {}
        assert quantities(raw) == (0, {}) and order_count(uid) == 1


@pytest.mark.asyncio
async def test_second_confirmation_epoch_stale_after_scoped_forget(client):
    raw, _ = web_user(diet="veg", budget=3500)
    with d.transaction() as db:
        uid = d.identify(db, raw).id
        db.get(d.User, uid).preferences = {"enabled": True, "cuisine": "South Indian"}
    seed(uid, [("D0001", True, False, 7)])
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, first = await api_turn(client, raw, "Reorder my last order", "high-value-history")
        assert first["kind"] == "preview" and first["cart"]["total"] == 2401
        _, second = await api_turn(client, raw, "yes", "high-value-history-first-yes")
        assert second["kind"] == "second"
        with d.transaction(False) as db:
            chat = db.get(d.Chat, agent.replay.scope_key(uid, uid))
            pending = chat.state["pending"]
            token = pending["confirmation_id"]
            second_token = pending["second_confirmation_id"]
            assert db.get(d.Preview, d.digest(token)).snapshot["_chat_history_epoch"] == {"actor": uid, "epoch": 0}
        p = await client.patch("/api/me", headers=bearer(raw), json={"preferences": {"enabled": True, "cuisine": ""}})
        assert p.status_code == 200
        stale = tool(t.Receipt, raw, co.place, confirmation_id=token, second_confirmation_id=second_token)
        assert not stale.ok and stale.code == "STALE"
        assert quantities(raw) == (2401, {"D0001": 7}) and order_count(uid) == 1


@pytest.mark.asyncio
async def test_prior_personalized_reply_epoch_rechecked_after_midturn_optout_on(monkeypatch):
    raw, uid = new_eval(diet="veg", budget=1000)
    seed(uid, ["D0001"])
    calls = []
    original = agent.Turn.personalization_current
    changed = False

    async def fake_intent(text, usage, **kwargs):
        return Intent(mode="search")

    async def fake_reply(answer, usage, context, previous, user_id):
        calls.append(previous)
        return context

    def concurrent_toggle(turn, epoch):
        nonlocal changed
        current = original(turn, epoch)
        if not changed:
            changed = True
            # Simulate profile memory off→on after the first check returned
            # current but before the old bounded reply is sent to the model.
            with d.transaction() as db:
                u = db.get(d.User, uid)
                u.preferences = with_memory_epoch(u.preferences, {"enabled": False})
                u.preferences = with_memory_epoch(u.preferences, {"enabled": True})
        return current

    monkeypatch.setattr(agent, "model_intent", fake_intent)
    monkeypatch.setattr(agent.replies, "enabled", lambda: True)
    monkeypatch.setattr(agent.replies, "contextualize", fake_reply)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "Show me dishes under 500", live=True))["kind"] == "options"
        assert calls == [None]
        monkeypatch.setattr(agent.Turn, "personalization_current", concurrent_toggle)
        assert (await turn(raw, uid, "Show me dishes under 400", live=True))["kind"] == "options"
        assert changed and calls == [None, None]
        assert quantities(raw) == (0, {}) and order_count(uid) == 1


@pytest.mark.asyncio
async def test_foreign_group_memory_commands_rejected_before_any_actor_preferences_change(client):
    host, _ = web_user(diet="veg", budget=1500)
    stranger, _ = web_user(diet="veg", budget=1500)
    with d.transaction() as db:
        h = d.identify(db, host); x = d.identify(db, stranger)
        hid, xid = h.id, x.id
        h.preferences = {"enabled": True, "cuisine": "Desserts", "spice": "mild"}
        x.preferences = {"enabled": True, "cuisine": "Chinese", "spice": "mild"}
        group = d.Cart(id=d.uid(), owner=hid, group=True)
        db.add(group); db.flush(); cid = group.id; revision = group.revision
    async with app_mod.app.router.lifespan_context(app_mod.app):
        for i, prompt in enumerate(("Remember spicy", "Forget only my spice preference", "Disable memory")):
            response, _ = await api_turn(client, stranger, prompt, f"foreign-memory-{i}", cid)
            assert response.status_code == 404 and response.json()["code"] == "NOT_FOUND"
        assert prefs(hid) == {"enabled": True, "cuisine": "Desserts", "spice": "mild"}
        assert prefs(xid) == {"enabled": True, "cuisine": "Chinese", "spice": "mild"}
        with d.transaction(False) as db:
            assert db.get(d.Cart, cid).revision == revision
            assert not db.scalar(d.select(d.Chat.id).where(d.Chat.owner == xid))
            assert not db.scalar(d.select(d.ChatRequest.id).where(d.ChatRequest.owner == xid))
        assert order_count(hid) == order_count(xid) == 0


@pytest.mark.asyncio
async def test_user_low_budget_compound_then_deictic_and_read_offer_preserves_basket(client):
    raw, _ = web_user(diet="veg", city="Delhi", budget=1000)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    async with app_mod.app.router.lifespan_context(app_mod.app):
        _, cap = await api_turn(client, raw, "set limit 119", "low-budget-cap")
        assert cap["kind"] == "cart" and cap["cart"]["budget"] == 119
        with d.transaction(False) as db:
            rev = db.get(d.Cart, uid).revision
        _, rejected = await api_turn(client, raw, "Add one vada pav aur isko 2 kardena", "low-budget-compound")
        assert rejected["kind"] in ("blocked", "no_match", "clarify"), rejected
        assert quantities(raw) == (0, {})
        with d.transaction(False) as db:
            cart = db.get(d.Cart, uid)
            assert cart.revision == rev and cart.rules["max_total"] == 119 and not cart.challenge
        _, control = await api_turn(client, raw, "add D0505", "low-budget-control")
        assert control["kind"] == "preview" and quantities(raw) == (92, {"D0505": 1})
        with d.transaction(False) as db:
            cart = db.get(d.Cart, uid); rev = cart.revision
        _, changed = await api_turn(client, raw, "Isko 2 kardo", "low-budget-deictic")
        assert changed["kind"] == "blocked" and quantities(raw) == (92, {"D0505": 1}), changed
        _, refused = await api_turn(client, raw, "Add one more vada pav?", "low-budget-increment")
        assert refused["kind"] == "blocked" and "184" in refused["text"] and "27" in refused["text"], refused
        _, alternative = await api_turn(client, raw, "Yes do it", "low-budget-read-accept")
        assert alternative["kind"] == "no_match" and "27" in alternative["text"], alternative
        assert quantities(raw) == (92, {"D0505": 1}) and order_count(uid) == 0
        with d.transaction(False) as db:
            cart = db.get(d.Cart, uid)
            assert cart.revision == rev and cart.rules["max_total"] == 119 and not cart.challenge
