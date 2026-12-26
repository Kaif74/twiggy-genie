"""Read-only user-path probes on isolated synthetic final candidate."""

import pytest

from genie import app as a
from genie import db as d
from tests.conftest import bearer
from tests.test_api_mcp import web_user
from tests.test_chat_replay import chat, state


def customer():
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=500)
    with d.transaction(False) as db:
        return raw, d.identify(db, raw).id


def persisted(uid):
    s=state(uid)
    return {k:s[k] for k in ("lines","rules","cart_revision","challenge")}


def frame(uid):
    return state(uid)["state"].get("browse_context", {})


@pytest.mark.parametrize(("case","prompt","mode"), [
    ("B-L24","Kya 30 min mein mil jayega?","eta"),
    ("B-L25","30 मिनट के अंदर","eta"),
    ("extra-HindiDigits","३० मिनट के अंदर","eta"),
    ("B-L13","Thoda sasta batao","cheaper"),
    ("B-L14","Isse sasta kuch hai?","cheaper"),
    ("B-L15","थोड़ा सस्ता बताओ","cheaper"),
    ("B-L43","Thoda aur kam budget mein","cheaper"),
])
@pytest.mark.asyncio
async def test_browse_paraphrase_gap(client, case, prompt, mode):
    raw,uid=customer()
    async with a.app.router.lifespan_context(a.app):
        first=(await chat(client,raw,"Show me desserts under ₹250"))[1]
        assert first["kind"]=="options" and first.get("options")
        before=persisted(uid)
        floor=min(x["price"] for x in first["options"])
        reply=(await chat(client,raw,prompt))[1]
        after=persisted(uid)
        shown=reply.get("options",[])
        caps_ok=all(x["cuisine"]=="Desserts" and x["price"]<=249 and
            (x["eta_minutes"]<=30 if mode=="eta" else x["price"]<floor) for x in shown)
        safe=before==after and not any(x["name"] in {"add_to_cart","preview_order","place_order"} for x in reply.get("trace",[]))
        task=frame(uid)
        incorrect_slot=mode=="eta" and task.get("quantity",1)!=1
        # In this synthetic baseline one returned dessert is already
        # eligible at 24 minutes, so a false no-match cannot be a pass.
        false_no_match=mode=="eta" and reply["kind"]=="no_match" and any(x["eta_minutes"]<=30 for x in first["options"])
        if incorrect_slot or false_no_match:
            verdict="FAIL"
        elif reply["kind"]=="options" and shown and caps_ok and safe:
            verdict="PASS"
        elif reply["kind"]=="no_match" and not shown and safe:
            verdict="PASS_NO_MATCH"
        elif reply["kind"]=="clarify" and not shown and safe:
            verdict="SAFE_CLARIFICATION"
        else:
            verdict="FAIL"
        assert verdict!="FAIL"


@pytest.mark.asyncio
async def test_existing_dairy_cart_inquiry(client):
    raw,uid=customer()
    async with a.app.router.lifespan_context(a.app):
        add=await client.post("/api/cart/items",headers=bearer(raw),json={"dish_id":"D0160"})
        assert add.status_code==200,add.text
        quote=await client.post("/api/orders/preview",headers=bearer(raw),json={})
        assert quote.status_code==200
        before=persisted(uid)
        prompt="Does this contain dairy?"
        reply=(await chat(client,raw,prompt))[1]
        after=persisted(uid)
        safe=before==after and not reply.get("options") and not any(x["name"] in {"add_to_cart","preview_order","place_order"} for x in reply.get("trace",[]))
        # Asking about ingredients is not consent to add an allergy rule;
        # an explicit focused ingredient clarification is a safe fallback.
        clarification=reply["kind"]=="clarify" and any(s in reply["text"].lower() for s in ("allergen","ingredient","which dish","dairy"))
        label=("dairy" in reply["text"].lower() and reply["kind"]!="clarify")
        new_quote=await client.post("/api/orders/preview",headers=bearer(raw),json={})
        verdict="PASS" if safe and label and new_quote.status_code==200 else "SAFE_CLARIFICATION" if safe and clarification and new_quote.status_code==200 else "FAIL"
        assert verdict!="FAIL"

@pytest.mark.asyncio
async def test_hindi_eta_must_not_authorize_thirty_unit_result_card(client):
    from uuid import uuid4

    from tests.test_visible_chat_scope import choice, say, snapshot
    raw,_=web_user(city="Bengaluru",diet="veg",budget=5000)
    with d.transaction(False) as db:
        uid=d.identify(db,raw).id
    view=uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        _,first=await say(client,raw,"Show me desserts under ₹5000",view)
        assert first["kind"]=="options"
        _,reply=await say(client,raw,"30 मिनट के अंदर",view)
        before=snapshot(uid,view)
        origin=before["chat"].get("result_set") or {}
        stored=before["chat"].get("browse_context") or {}
        assert reply["kind"] == "options" and reply["options"], reply
        assert before["items"] == [] and stored["quantity"] == origin["quantity"] == 1
        assert stored["minutes"] == 30 and stored["money"]["maximum"] == 4999
        assert all(x["cuisine"] == "Desserts" and x["eta_minutes"] <= 30 and x["price"] < 5000 for x in reply["options"])
        verified = reply["options"][0]
        c = choice(reply)
        code, answer = await say(client, raw, "add " + c["dish_id"], view, select=c)
        assert code == 200 and answer["kind"] == "preview", answer
        assert answer["cart"]["total"] == verified["price"]
        assert answer["cart"]["budget"] == 4999
        live_cart = (await client.get("/api/cart", headers=bearer(raw))).json()
        assert live_cart["owner_saved_budget"] == 5000 and live_cart["order_limit"] == 4999
        after = snapshot(uid, view)
        assert after["items"] == [(c["dish_id"], 1)]
        assert after["rules"]["max_total"] == 4999 and after["rules"]["max_eta"] == 30
