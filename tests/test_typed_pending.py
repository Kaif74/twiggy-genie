"""Stateful conversation capability regressions; isolated synthetic carts only."""
import pytest

from genie import app as app_mod
from genie import commerce as co
from genie import db as d
from genie import tools as t
from tests.conftest import bearer
from tests.test_agent import cart_for, new_eval, order_count, quantities, tool, turn
from tests.test_api_mcp import web_user


def chat_state(uid, cart_id=None):
    with d.transaction(False) as db:
        row = db.get(d.Chat, d.digest(uid + "|" + str(cart_id)))
        return row.state if row else {}


def quote_stage(token):
    with d.transaction(False) as db:
        return db.get(d.Preview, d.digest(token)).stage


def quote_token(uid, cart_id=None):
    pending = chat_state(uid, cart_id)["pending"]
    return pending.get("confirmation_id") or pending["args"]["confirmation_id"]


@pytest.mark.parametrize("intermediary", ["view cart", "first one", "not sure"])
@pytest.mark.asyncio
async def test_line_clarification_survives_read_only_or_ambiguous_intermediary(intermediary):
    raw, uid = new_eval(city="Delhi", budget=1200)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0505")
        await turn(raw, uid, "add D0522")
        assert (await turn(raw, uid, "make it three"))["kind"] == "clarify"
        read = await turn(raw, uid, intermediary)
        assert read["kind"] in ("cart", "clarify"), read
        focused = await turn(raw, uid, "D0505")
        assert focused["kind"] == "preview", focused
        assert quantities(raw) == (368, {"D0505": 3, "D0522": 1})
        # Once consumed, another bare old line code is not an add.
        assert (await turn(raw, uid, "D0522"))["kind"] == "clarify"
        assert quantities(raw) == (368, {"D0505": 3, "D0522": 1})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_explicit_decline_revokes_checkout_capability_and_preserves_cart():
    raw, uid = new_eval(city="Delhi", budget=1200)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "add D0505"))["kind"] == "preview"
        token = quote_token(uid)
        assert quote_stage(token) == "first"
        assert (await turn(raw, uid, "no thanks"))["kind"] == "declined"
        assert quote_stage(token) == "stale"
        stale = tool(t.Receipt, raw, co.place, confirmation_id=token)
        assert not stale.ok and stale.code == "STALE"
        assert quantities(raw) == (92, {"D0505": 1})
        assert (await turn(raw, uid, "yes"))["kind"] == "clarify"
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_discarding_chat_does_not_leave_its_quote_or_revoke_new_direct_quote(client):
    raw, _ = web_user(city="Delhi", budget=1200)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "add D0505"))["kind"] == "preview"
        old = quote_token(uid)
        assert (await client.post("/api/chat/reset", headers=bearer(raw), json={})).status_code == 200
        assert quote_stage(old) == "stale"
        # A separate direct review must not be invalidated by discarding
        # an earlier chat's capability.
        assert (await turn(raw, uid, "review cart"))["kind"] == "preview"
        chat_quote = quote_token(uid)
        direct = tool(t.Quote, raw, co.preview)
        assert quote_stage(chat_quote) == "stale"
        assert quote_stage(direct.confirmation_id) == "first"
        assert (await client.post("/api/chat/reset", headers=bearer(raw), json={})).status_code == 200
        assert quote_stage(direct.confirmation_id) == "first"
        assert quantities(raw) == (92, {"D0505": 1})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_no_thanks_clears_displayed_option_authority():
    raw, uid = new_eval(diet="veg", budget=1200)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        found = await turn(raw, uid, "Show desserts under 250")
        assert found["kind"] == "options"
        code = found["options"][1]["id"]
        assert (await turn(raw, uid, "no thanks"))["kind"] == "declined"
        assert (await turn(raw, uid, "second one"))["kind"] == "clarify"
        assert quantities(raw) == (0, {})
        assert (await turn(raw, uid, code))["kind"] == "clarify"
        assert quantities(raw) == (0, {})
        assert (await turn(raw, uid, "add " + code))["kind"] == "preview"
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_decline_line_question_never_turns_old_bare_code_into_add():
    raw, uid = new_eval(city="Delhi", budget=1200)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0505")
        await turn(raw, uid, "add D0522")
        assert (await turn(raw, uid, "make it three"))["kind"] == "clarify"
        await turn(raw, uid, "no thanks")
        before = quantities(raw)
        assert (await turn(raw, uid, "D0505"))["kind"] == "clarify"
        assert quantities(raw) == before
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_read_only_alternative_acceptance_uses_remaining_not_whole_budget():
    raw, uid = new_eval(city="Delhi", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "set limit 119")
        assert (await turn(raw, uid, "add D0505"))["kind"] == "preview"
        rejected = await turn(raw, uid, "Add one more vada pav?")
        assert rejected["kind"] == "blocked" and "184" in rejected["text"]
        # ₹27 remains. A read-only acceptance must not silently broaden the
        # basket's whole-order cap or search for unaffordable additions.
        reply = await turn(raw, uid, "Yes do it")
        assert reply["kind"] == "no_match", reply
        assert "27" in reply["text"]
        assert not [r for r in reply["trace"] if r["name"] in {"add_to_cart", "preview_order", "place_order"}]
        assert quantities(raw) == (92, {"D0505": 1})
        assert cart_for(uid).rules["max_total"] == 119
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_current_read_only_alternative_can_offer_affordable_new_item():
    raw, uid = new_eval(city="Delhi", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "set limit 250")
        await turn(raw, uid, "add D0505")
        rejected = await turn(raw, uid, "make it three")
        assert rejected["kind"] == "blocked"
        reply = await turn(raw, uid, "haan kardo")
        assert reply["kind"] == "options", reply
        assert all(x["price"] <= 158 and x["restaurant"] == "Dosa Cafe 21" for x in reply["options"])
        assert quantities(raw) == (92, {"D0505": 1}) and order_count(uid) == 0
        assert cart_for(uid).rules["max_total"] == 250
        # A following explicit selection is a distinct, authorized edit.
        choice = reply["options"][0]
        selected = await turn(raw, uid, "add it")
        assert selected["kind"] == "preview"
        assert quantities(raw)[0] == 92 + choice["price"]
        assert cart_for(uid).rules["max_total"] == 250


@pytest.mark.asyncio
async def test_budget_decline_revokes_only_matching_challenge():
    raw, uid = new_eval(city="Delhi", budget=119)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0505")
        assert (await turn(raw, uid, "Add one more Vada Pav"))["kind"] == "budget"
        challenge = cart_for(uid).challenge
        assert challenge.get("key")
        await turn(raw, uid, "no")
        assert cart_for(uid).challenge == {}
        assert quantities(raw) == (92, {"D0505": 1})
        assert (await turn(raw, uid, "yes"))["kind"] == "clarify"
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_read_offer_affirmatives_are_not_checkout_or_budget_authority():
    raw, uid = new_eval(city="Delhi", budget=119)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0505")
        old = quote_token(uid)
        answer = await turn(raw, uid, "Yes do it")
        assert answer["kind"] == "clarify", answer
        assert quote_stage(old) == "stale"
        assert order_count(uid) == 0
        assert (await turn(raw, uid, "Add one more Vada Pav"))["kind"] == "budget"
        answer = await turn(raw, uid, "sure")
        assert answer["kind"] == "clarify", answer
        assert cart_for(uid).challenge == {}
        assert quantities(raw) == (92, {"D0505": 1}) and order_count(uid) == 0

@pytest.mark.asyncio
async def test_second_checkout_question_decline_revokes_exact_second_token():
    raw, uid = new_eval(budget=5000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0001")
        assert (await turn(raw, uid, "make it six"))["kind"] == "preview"
        old = quote_token(uid)
        second = await turn(raw, uid, "yes")
        assert second["kind"] == "second" and quote_stage(old) == "second"
        pending = chat_state(uid)["pending"]
        token = pending["second_confirmation_id"]
        assert (await turn(raw, uid, "sure"))["kind"] == "clarify"
        assert quote_stage(old) == "stale"
        stale = tool(t.Receipt, raw, co.place, confirmation_id=old, second_confirmation_id=token)
        assert not stale.ok and stale.code == "STALE"
        assert quantities(raw) == (2058, {"D0001": 6})
        assert order_count(uid) == 0


@pytest.mark.asyncio
async def test_decline_does_not_revoke_newer_separately_issued_budget_challenge():
    raw, uid = new_eval(city="Delhi", budget=119)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0505")
        assert (await turn(raw, uid, "Add one more Vada Pav"))["kind"] == "budget"
        old = cart_for(uid).challenge["key"]
        newer = tool(t.Basket, raw, co.change, dish_id="D0522")
        assert newer.budget_challenge
        assert cart_for(uid).challenge["key"] != old
        current = cart_for(uid).challenge
        await turn(raw, uid, "no thanks")
        assert cart_for(uid).challenge == current
        assert quantities(raw) == (92, {"D0505": 1}) and order_count(uid) == 0


@pytest.mark.asyncio
async def test_expired_and_legacy_pending_quote_fails_closed():
    raw, uid = new_eval(city="Delhi", budget=1200)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0505")
        old = quote_token(uid)
        with d.transaction() as db:
            row = db.get(d.Chat, d.digest(uid + "|None"))
            state = dict(row.state)
            state["pending"] = {**state["pending"], "expires_at": d.now() - 1}
            row.state = state
        assert (await turn(raw, uid, "yes"))["kind"] == "clarify"
        assert quote_stage(old) == "stale"
        await turn(raw, uid, "review cart")
        old = quote_token(uid)
        with d.transaction() as db:
            row = db.get(d.Chat, d.digest(uid + "|None"))
            row.state = {**row.state, "pending": {"kind":"preview", "args":{"confirmation_id":old}}}
        assert (await turn(raw, uid, "yes"))["kind"] == "clarify"
        assert quote_stage(old) == "stale" and order_count(uid) == 0


@pytest.mark.asyncio
async def test_declining_guest_chat_cannot_revoke_host_checkout_or_other_cart():
    host, hid = new_eval(city="Delhi", budget=1200)
    guest, gid = new_eval(city="Delhi", budget=1200)
    with d.transaction() as db:
        group=d.Cart(id=d.uid(), owner=hid, group=True)
        db.add(group)
        db.flush()
        cid=group.id
        db.add(d.Member(cart=cid, user=gid))
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(host, hid, "add D0505", cid))["kind"] == "preview"
        quote=quote_token(hid, cid)
        assert (await turn(guest, gid, "no thanks", cid))["kind"] == "declined"
        assert quote_stage(quote) == "first"
        assert (await turn(host, hid, "no thanks"))["kind"] == "declined"
        assert quote_stage(quote) == "first"
        assert (await turn(host, hid, "no thanks", cid))["kind"] == "declined"
        assert quote_stage(quote) == "stale"
        assert order_count(hid) == order_count(gid) == 0


@pytest.mark.asyncio
async def test_stale_line_question_after_cart_view_cannot_become_add():
    raw, uid = new_eval(city="Delhi", budget=1500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0505")
        await turn(raw, uid, "add D0522")
        assert (await turn(raw, uid, "make it three"))["kind"] == "clarify"
        line=tool(t.Basket, raw, co.cart).items[0]
        assert tool(t.Basket, raw, co.change, operation="set", line_id=line.line_id, quantity=2).ok
        assert (await turn(raw, uid, "view cart"))["kind"] == "cart"
        before=quantities(raw)
        assert (await turn(raw, uid, "D0505"))["kind"] == "clarify"
        assert quantities(raw)==before and order_count(uid)==0


@pytest.mark.asyncio
async def test_qualified_swap_survives_view_cart_without_reinterpreting_bare_id():
    raw, uid = new_eval(budget=2000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0601")
        await turn(raw, uid, "add D0618")
        assert (await turn(raw, uid, "swap the paneer for something less spicy"))["kind"] == "clarify"
        assert (await turn(raw, uid, "view cart"))["kind"] == "cart"
        assert (await turn(raw, uid, "D0601"))["kind"] == "preview"
        new=quantities(raw)[1]
        assert new.pop("D0618")==1 and "D0601" not in new and list(new.values())==[1]
        assert d.DISH[next(iter(new))]["spice_level"]<4
        assert order_count(uid)==0


@pytest.mark.asyncio
async def test_stale_read_offer_cannot_accept_after_cart_changed():
    raw, uid = new_eval(city="Delhi", budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "set limit 119")
        await turn(raw, uid, "add D0505")
        assert (await turn(raw, uid, "Add one more Vada Pav"))["kind"] == "blocked"
        line=tool(t.Basket, raw, co.cart).items[0]
        assert tool(t.Basket, raw, co.change, operation="remove", line_id=line.line_id).ok
        answer=await turn(raw, uid, "Yes do it")
        assert answer["kind"]=="clarify"
        assert not [r for r in answer["trace"] if r["name"] in {"search_restaurants","add_to_cart","preview_order","place_order"}]
        assert quantities(raw)==(0,{}) and cart_for(uid).rules["max_total"]==119
        assert order_count(uid)==0

@pytest.mark.asyncio
async def test_scope_mismatch_and_malformed_pending_are_not_authority():
    raw, uid = new_eval(city="Delhi", budget=1200)
    with d.transaction() as db:
        group=d.Cart(id=d.uid(), owner=uid, group=True)
        db.add(group)
        db.flush()
        cid=group.id
    async with app_mod.app.router.lifespan_context(app_mod.app):
        assert (await turn(raw, uid, "add D0505"))["kind"]=="preview"
        personal=quote_token(uid)
        raw_question=chat_state(uid)["pending"]
        with d.transaction() as db:
            db.add(d.Chat(
                id=d.digest(uid+"|"+cid), owner=uid, revision=0,
                state={"pending":raw_question},busy=0,
            ))
        assert (await turn(raw, uid, "yes", cid))["kind"]=="clarify"
        assert quote_stage(personal)=="first"
        # Even if the pending scope fields are forged to the current group,
        # the actual stored checkout token belongs to a different cart.
        with d.transaction() as db:
            row=db.get(d.Chat,d.digest(uid+"|"+cid))
            row.state={"pending":{**raw_question,"cart":cid,"revision":0}}
        assert (await turn(raw,uid,"yes",cid))["kind"]=="clarify"
        assert quote_stage(personal)=="first" and order_count(uid)==0
        with d.transaction() as db:
            row=db.get(d.Chat,d.digest(uid+"|"+cid))
            row.state={"pending":{"version":2,"kind":[],"actor":uid,"cart":cid},"options":None}
        assert (await turn(raw, uid, "yes", cid))["kind"]=="clarify"
        assert quote_stage(personal)=="first"
        assert quantities(raw,cid)==(0,{}) and order_count(uid)==0


@pytest.mark.asyncio
async def test_cross_kind_confirmation_phrases_cannot_raise_budget_or_order():
    raw, uid = new_eval(city="Delhi", budget=119)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0505")
        old=quote_token(uid)
        assert (await turn(raw, uid, "raise the limit"))["kind"]=="clarify"
        assert quote_stage(old)=="stale"
        assert (await turn(raw, uid, "Add one more Vada Pav"))["kind"]=="budget"
        assert (await turn(raw, uid, "confirm order"))["kind"]=="clarify"
        assert cart_for(uid).challenge=={}
        assert quantities(raw)==(92,{"D0505":1}) and order_count(uid)==0


@pytest.mark.asyncio
async def test_stale_chat_budget_yes_does_not_replace_newer_direct_challenge():
    raw, uid = new_eval(city="Delhi", budget=119)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw, uid, "add D0505")
        assert (await turn(raw, uid, "Add one more Vada Pav"))["kind"] == "budget"
        newer = tool(t.Basket, raw, co.change, dish_id="D0522")
        assert newer.budget_challenge
        current = cart_for(uid).challenge
        assert (await turn(raw, uid, "yes"))["kind"] == "clarify"
        assert cart_for(uid).challenge == current
        assert quantities(raw) == (92, {"D0505": 1}) and order_count(uid) == 0


def test_direct_stale_budget_token_cannot_replace_new_challenge_or_apply_within_cap():
    raw, uid = new_eval(city="Delhi", budget=119)
    basket = tool(t.Basket, raw, co.change, dish_id="D0505")
    assert basket.ok
    line = basket.items[0].line_id
    old = tool(t.Basket, raw, co.change, operation="set", line_id=line, quantity=2)
    assert old.budget_challenge
    newer = tool(t.Basket, raw, co.change, dish_id="D0522")
    assert newer.budget_challenge
    current = cart_for(uid).challenge
    stale = tool(t.Basket, raw, co.change, operation="set", line_id=line, quantity=2,
                 budget_approval=old.budget_challenge)
    assert not stale.ok and stale.code == "STALE"
    assert cart_for(uid).challenge == current and quantities(raw) == (92, {"D0505": 1})
    assert tool(t.Basket, raw, co.change, operation="remove", line_id=line).ok
    # A previously issued/invalidated token cannot authorize a fresh edit,
    # even when the new basket amount would be within the saved budget.
    stale = tool(t.Basket, raw, co.change, dish_id="D0505", budget_approval=old.budget_challenge)
    assert not stale.ok and stale.code == "STALE"
    assert quantities(raw) == (0, {}) and order_count(uid) == 0


@pytest.mark.parametrize("view", ["cart", "view cart", "show cart", "show my cart"])
@pytest.mark.asyncio
async def test_cart_view_retires_ordinary_recommendation_references(view):
    raw,uid=new_eval(diet="veg",budget=1200)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        options=await turn(raw,uid,"Show me desserts under 250")
        assert options["kind"]=="options"
        code=options["options"][0]["id"]
        assert (await turn(raw,uid,view))["kind"]=="cart"
        assert (await turn(raw,uid,"add it"))["kind"]=="clarify"
        assert (await turn(raw,uid,"second one"))["kind"]=="clarify"
        assert (await turn(raw,uid,code))["kind"]=="clarify"
        assert quantities(raw)==(0,{}) and order_count(uid)==0
        fresh=await turn(raw,uid,"Show me desserts under 160")
        assert fresh["kind"]=="options"
        assert (await turn(raw,uid,"add it"))["kind"]=="preview"
        assert cart_for(uid).rules["max_total"]==159
        assert order_count(uid)==0


@pytest.mark.asyncio
async def test_cart_view_preserves_current_typed_read_offer_not_old_options():
    raw,uid=new_eval(city="Delhi",budget=1000)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await turn(raw,uid,"set limit 119")
        await turn(raw,uid,"add D0505")
        assert (await turn(raw,uid,"Add one more Vada Pav"))["kind"]=="blocked"
        assert (await turn(raw,uid,"view cart"))["kind"]=="cart"
        answer=await turn(raw,uid,"Yes do it")
        assert answer["kind"]=="no_match" and "27" in answer["text"]
        assert quantities(raw)==(92,{"D0505":1})
        assert cart_for(uid).rules["max_total"]==119 and order_count(uid)==0
