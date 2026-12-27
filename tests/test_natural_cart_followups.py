"""Grounded natural cart requests, using real local ASGI/MCP and persisted state."""
from uuid import uuid4

import pytest

from genie import app as a
from genie import chat_replay as replay
from genie import db as d
from genie.cart_actions import literal_followup_quantity, natural_cart_request
from tests.conftest import bearer
from tests.test_cart_read_policy import group_for
from tests.test_cart_reference_rollout import raw_actor
from tests.test_contextual_replies import fake_provider  # noqa: F401
from tests.test_visible_chat_scope import say, snapshot

MODES = ["off", "verified", "full"]


def configure(monkeypatch, mode):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)


async def chat(client, raw, text, view, **kwargs):
    code, response = await say(client, raw, text, view, **kwargs)
    assert code == 200, response
    return response


def protected(uid, view, cid=None):
    state = snapshot(uid, view, cid)
    return state["items"], state["cart_revision"], state["rules"]


def assert_no_place(reply):
    assert all(row["name"] != "place_order" for row in reply["trace"])


def assert_no_quote(uid, view, cid=None):
    state = snapshot(uid, view, cid)
    assert (state["chat"].get("pending") or {}).get("kind") not in {
        "checkout_first", "checkout_second",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(("prompt", "count", "expected"), [
    ("could you remove one of those?", 3, 2),
    ("remove one of those", 3, 2),
    ("can you remove one Vada Pav?", 3, 2),
    ("ek Vada Pav hata do", 3, 2),
    ("could you remove one of those?", 1, 0),
    ("इसको तीन कर दो", 2, 3),
    ("isko teen kar do", 2, 3),
    ("could you make it three?", 2, 3),
])
async def test_exact_cart_followup_edits_one_line(client, monkeypatch, mode, prompt, count, expected):
    configure(monkeypatch, mode)
    raw, uid = raw_actor(city="Delhi")
    view, rid = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, f"add {count} D0505", view)
        before = snapshot(uid, view)
        reply = await chat(client, raw, prompt, view, rid=rid)
        after = snapshot(uid, view)
        assert after["items"] == ([("D0505", expected)] if expected else [])
        assert after["cart_revision"] == before["cart_revision"] + 1
        assert after["rules"] == before["rules"]
        assert reply["kind"] == ("preview" if expected else "cart")
        assert reply["cart"]["total"] == 92 * expected
        assert_no_place(reply)
        assert await chat(client, raw, prompt, view, rid=rid) == reply
        assert snapshot(uid, view) == after


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("prompt", [
    "could you remove one of those?",
    "इसको तीन कर दो",
])
@pytest.mark.parametrize("setup", ["foreign", "stale", "multiple", "visible", "reset", "expired"])
async def test_deictic_requires_the_actual_current_same_view_cart(client, monkeypatch, mode, prompt, setup):
    configure(monkeypatch, mode)
    raw, uid = raw_actor(city="Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "add 2 D0505", view)
        if setup == "foreign":
            view = uuid4().hex
        elif setup == "stale":
            await chat(client, raw, "add D0505", uuid4().hex)
        elif setup == "multiple":
            await chat(client, raw, "add D0515", view)
        elif setup == "visible":
            found = await chat(client, raw, "show Vada Pav (Large) from Dosa Cafe 21", view)
            assert found["kind"] == "options"
        elif setup == "expired":
            with d.transaction() as db:
                chat_row = db.get(d.Chat, replay.scope_key(uid, uid, view))
                db.get(d.ChatRequest, chat_row.last_id).created = d.now() - 301
        else:
            response = await client.post("/api/chat/reset", headers=bearer(raw), json={"view_id": view})
            assert response.status_code == 200
        before = protected(uid, view)
        reply = await chat(client, raw, prompt, view)
        assert reply["kind"] in {"clarify", "blocked"}
        assert protected(uid, view) == before
        assert_no_place(reply)
        assert_no_quote(uid, view)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("prompt", [
    "could you remove one of those if it is spicy?",
    "don't remove one of those",
    "what if I remove one of those?",
    "remove one of those or add another",
    "इसको तीन मत करो",
    "इसको तीन कर दो अगर सस्ता है",
    "isko teen kar do or add a dosa",
    "एक वडा पाव हटा दो",  # no exact catalogue label; never transliterate by guessing
])
async def test_unresolved_or_nonaffirmative_aliases_do_not_edit(client, monkeypatch, mode, prompt):
    configure(monkeypatch, mode)
    raw, uid = raw_actor(city="Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "add 2 D0505", view)
        before = protected(uid, view)
        reply = await chat(client, raw, prompt, view)
        assert protected(uid, view) == before
        assert_no_place(reply)
        assert_no_quote(uid, view)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("prompt", [
    "can you show my current order total and review it?",
    "ab cart review kar do",
    "मेरा कार्ट दिखाओ और ऑर्डर रिव्यू करो",
    "can you review my cart?",
    "please review my cart",
])
async def test_explicit_review_is_only_a_current_quote(client, monkeypatch, mode, prompt):
    configure(monkeypatch, mode)
    raw, uid = raw_actor(city="Delhi")
    view, rid = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "add 3 D0505", view)
        before = protected(uid, view)
        response = await chat(client, raw, prompt, view, rid=rid)
        assert response["kind"] == "preview" and response["cart"]["total"] == 276
        assert protected(uid, view) == before
        pending = snapshot(uid, view)["chat"]["pending"]
        assert pending["kind"] == "checkout_first" and pending["total"] == 276
        with d.transaction(False) as db:
            rows = db.scalars(d.select(d.Preview).where(d.Preview.cart == uid)).all()
            assert len(rows) == 2 and sorted(row.stage for row in rows) == ["first", "stale"]
        assert_no_place(response)
        assert await chat(client, raw, prompt, view, rid=rid) == response
        with d.transaction(False) as db:
            assert len(db.scalars(d.select(d.Preview).where(d.Preview.cart == uid)).all()) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("prompt", [
    "what is my current order total?",
    "mera cart total kitna hai",
    "show my cart but don't review it",
    "what if I review the cart?",
    "don't review my cart",
    "can you review my cart and place the order?",
])
async def test_total_read_or_nonreview_cannot_keep_or_create_quote(client, monkeypatch, mode, prompt):
    configure(monkeypatch, mode)
    raw, uid = raw_actor(city="Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "add 3 D0505", view)
        before = protected(uid, view)
        response = await chat(client, raw, prompt, view)
        assert protected(uid, view) == before
        if natural_cart_request(prompt) == "read":
            assert response["kind"] == "cart" and response["cart"]["total"] == 276
        assert_no_place(response)
        assert_no_quote(uid, view)
        # The old confirmation is stale; a generic Yes must not place an order.
        answer = await chat(client, raw, "yes", view)
        assert_no_place(answer)
        assert protected(uid, view) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_cap_and_empty_review_stay_authoritative(client, monkeypatch, mode):
    configure(monkeypatch, mode)
    raw, uid = raw_actor(city="Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        assert (await chat(client, raw, "can you review my cart?", view))["kind"] == "blocked"
        await chat(client, raw, "add 2 D0505", view)
        await chat(client, raw, "set limit 200", view)
        before = protected(uid, view)
        response = await chat(client, raw, "इसको तीन कर दो", view)
        assert response["kind"] == "blocked" and protected(uid, view) == before
        assert_no_quote(uid, view)
        await chat(client, raw, "I am allergic to gluten", view)
        before = protected(uid, view)
        response = await chat(client, raw, "ab cart review kar do", view)
        assert response["kind"] == "blocked"
        assert protected(uid, view) == before
        assert_no_quote(uid, view)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_group_guest_cannot_edit_hosts_line_or_preview_group(client, monkeypatch, mode):
    configure(monkeypatch, mode)
    host, host_uid = raw_actor(city="Delhi")
    guest, guest_uid = raw_actor(city="Delhi")
    cid, hv, gv = group_for(host, guest), uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, host, "add 3 D0505", hv, cid=cid)
        await chat(client, guest, "show my cart", gv, cid=cid)
        before = protected(guest_uid, gv, cid)
        for prompt in ("could you remove one of those?", "can you remove one Vada Pav?", "इसको तीन कर दो"):
            reply = await chat(client, guest, prompt, gv, cid=cid)
            assert reply["kind"] in {"clarify", "blocked"} and protected(guest_uid, gv, cid) == before
            assert_no_place(reply)
        reply = await chat(client, guest, "can you review my cart?", gv, cid=cid)
        assert reply["kind"] == "blocked"
        assert protected(guest_uid, gv, cid) == before
        assert_no_quote(guest_uid, gv, cid)
        # The actual owner can modify exactly their own line using the same current proof.
        await chat(client, host, "show my cart", hv, cid=cid)
        reply = await chat(client, host, "could you remove one of those?", hv, cid=cid)
        assert reply["kind"] == "preview" and snapshot(host_uid, hv, cid)["items"] == [("D0505", 2)]


@pytest.mark.parametrize("prompt", [
    "could you remove one of those if it is spicy?",
    "could you remove one of those and add more?",
    "क्या इसको तीन कर दो",
    "इसको तीन मत करो",
    "इसको तीन कर दो?",
    "if you say could you remove one of those",
    "could you remove one of those? then add one",
    '"could you remove one of those?"',
    "could you remove one of those？then add one",
])
def test_literal_edit_is_complete_and_positive(prompt):
    assert literal_followup_quantity(prompt) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_exact_new_cart_requests_need_no_model_authority(client, monkeypatch, fake_provider, mode):  # noqa: F811
    configure(monkeypatch, mode)
    calls, proposed, settings = fake_provider
    proposed.update({"mode": "order", "query": "dosa", "quantity": 99, "spend": 9999})
    settings["intent_failure"] = True
    raw, uid = raw_actor(city="Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "add 2 D0505", view)
        count = len(calls)
        review = await chat(client, raw, "can you show my current order total and review it?", view)
        assert review["kind"] == "preview" and review["cart"]["total"] == 184
        set_three = await chat(client, raw, "इसको तीन कर दो", view)
        assert set_three["kind"] == "preview" and set_three["cart"]["total"] == 276
        decrement = await chat(client, raw, "could you remove one of those?", view)
        assert decrement["kind"] == "preview" and decrement["cart"]["total"] == 184
        assert snapshot(uid, view)["items"] == [("D0505", 2)]
        assert len(calls) == count
        for result in (review, set_three, decrement):
            assert_no_place(result)
