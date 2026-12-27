"""Actual graph/API acceptance for one-shot ambiguous card quantities."""
from uuid import uuid4

import pytest

from genie import app as a
from genie import chat_replay as replay
from genie import db as d
from tests.conftest import bearer
from tests.test_cart_reference_rollout import chat, raw_actor, read_only
from tests.test_verified_quantity_target_fence import mode, provider_wire, unchanged  # noqa: F401
from tests.test_visible_chat_scope import choice, say, snapshot


async def issue(client, raw, uid, view, prompt="show Quinoa Salad from Tadka Co 57", count="two"):
    found = await chat(client, raw, prompt, view)
    assert found["kind"] == "options", found
    assert len(found["options"]) > 1
    before = snapshot(uid, view)
    reply = await chat(client, raw, f"add {count} of these", view)
    assert reply["kind"] == "clarify", reply
    read_only(reply)
    after = snapshot(uid, view)
    unchanged(before, after)
    assert after["chat"].get("result_set") is None
    question = after["chat"]["pending"]
    assert question["kind"] == "card_choice"
    assert question["actor"] == uid and question["cart"] == uid
    assert question["view_scope_hash"] == replay.scope_key(uid, uid, view)
    assert question["proof"]["id"] == found["result_set"]["id"]
    assert question["proof"]["options"] == [x["id"] for x in found["options"]]
    assert question["quantity"] == {"one": 1, "two": 2, "three": 3}[count]
    assert question["revision"] == before["cart_revision"]
    return found, after


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("answer", ["the second option", "dusra wala", "दूसरा वाला", "code", "name", "venue"])
async def test_card_question_exact_single_action(client, monkeypatch, provider_wire, flag, answer):  # noqa: F811
    mode(monkeypatch, flag)
    calls, _ = provider_wire
    raw, uid = raw_actor("Delhi", budget=2000)
    view, rid = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        found, before = await issue(client, raw, uid, view)
        candidate = found["options"][1]
        if answer in ("name", "venue"):
            # A plain base label also describes the other displayed variants;
            # only a unique explicit variant is a sufficient name answer.
            candidate = next(row for row in found["options"] if "(" in row["name"])
        if answer == "code":
            answer = candidate["id"]
        elif answer == "name":
            answer = candidate["name"]
        elif answer == "venue":
            answer = f"{candidate['name']} from {candidate['restaurant']}"
        prev_calls = len(calls)
        status, reply = await say(client, raw, answer, view, rid=rid)
        assert status == 200 and reply["kind"] == "preview", reply
        assert reply["cart"]["total"] == 2 * candidate["price"]
        after = snapshot(uid, view)
        assert after["items"] == [(candidate["id"], 2)]
        assert after["cart_revision"] == before["cart_revision"] + 1
        assert after["chat"]["pending"]["kind"] == "checkout_first"
        assert len(calls) == prev_calls
        assert (await say(client, raw, answer, view, rid=rid)) == (status, reply)
        assert snapshot(uid, view)["items"] == after["items"]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("answer", [
    "yes", "the latter", "Quinoa Salad", "second option?", "add three of these",
    "don't add the second option", "if I choose second option",
])
async def test_ambiguous_question_consumes_without_writing(
    client, monkeypatch, provider_wire, flag, answer,  # noqa: F811
):
    mode(monkeypatch, flag)
    raw, uid = raw_actor("Delhi", budget=2000)
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        found, before = await issue(client, raw, uid, view)
        response = await chat(client, raw, answer, view)
        assert response["kind"] in ("clarify", "declined")
        read_only(response)
        unchanged(before, snapshot(uid, view))
        assert snapshot(uid, view)["chat"].get("pending") is None
        repeated = await chat(client, raw, found["options"][1]["id"], view)
        assert repeated["kind"] == "clarify"
        read_only(repeated)
        unchanged(before, snapshot(uid, view))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("interruption", ["cart", "hi", "no", "reset", "expiry", "revision", "foreign"])
async def test_stale_or_other_view_answer_cannot_write(
    client, monkeypatch, provider_wire, flag, interruption,  # noqa: F811
):
    mode(monkeypatch, flag)
    raw, uid = raw_actor("Delhi", budget=2000)
    view, other = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        found, old = await issue(client, raw, uid, view)
        did = found["options"][1]["id"]
        if interruption == "reset":
            reset = await client.post("/api/chat/reset", headers=bearer(raw), json={"view_id": view})
            assert reset.status_code == 200
        elif interruption == "expiry":
            with d.transaction() as db:
                row = db.get(d.Chat, replay.scope_key(uid, uid, view))
                pending = row.state["pending"]
                row.state = {**row.state, "pending": {**pending, "expires_at": d.now() - 1}}
        elif interruption == "revision":
            response = await chat(client, raw, "add " + found["options"][0]["id"], other)
            assert response["kind"] == "preview"
        elif interruption != "foreign":
            await chat(client, raw, interruption, view)
        target = other if interruption == "foreign" else view
        before = snapshot(uid, target)
        response = await chat(client, raw, did, target)
        assert response["kind"] == "clarify", response
        read_only(response)
        unchanged(before, snapshot(uid, target))
        status, stale = await say(client, raw, "add " + did, target, select=choice(found, did))
        assert status == 409 and stale["code"] == "STALE_SELECTION", stale
        unchanged(before, snapshot(uid, target))
        if interruption != "revision":
            assert before["items"] == old["items"]
            assert (await chat(client, raw, "add " + did, target))["kind"] == "preview"
            assert snapshot(uid, target)["items"] == [(did, 1)]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_quantity_choice_revalidates_original_price_constraint(client, monkeypatch, provider_wire, flag):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = raw_actor(budget=2000)
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        found, before = await issue(client, raw, uid, view, "any dessert under 240")
        assert found["options"][0]["price"] * 2 >= 240
        response = await chat(client, raw, "first option", view)
        assert response["kind"] == "clarify", response
        assert "limit" in response["text"]
        read_only(response)
        unchanged(before, snapshot(uid, view))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_retired_context_is_only_a_denial_for_same_actor_cart(client, monkeypatch, provider_wire, flag):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = raw_actor("Delhi", budget=2000)
    other_raw, other_uid = raw_actor("Delhi", budget=2000)
    view, other = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        found, before = await issue(client, raw, uid, view)
        did = found["options"][1]["id"]
        # An unrelated actor's deliberate fresh bare ID retains the legacy
        # shortcut, without importing the other actor's pending quantity.
        assert (await chat(client, other_raw, did, other))["kind"] == "preview"
        assert snapshot(other_uid, other)["items"] == [(did, 1)]
        unchanged(before, snapshot(uid, view))
        # A valid current scope's fresh visible cards likewise remain usable.
        fresh = await chat(client, raw, "show Quinoa Salad from Tadka Co 57", other)
        assert fresh["options"][1]["id"] == did
        assert (await chat(client, raw, "add the second option", other))["kind"] == "preview"
        assert snapshot(uid, other)["items"] == [(did, 1)]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_documented_first_card_shortcut_remains(client, monkeypatch, provider_wire, flag):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = raw_actor("Delhi", budget=2000)
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        found = await chat(client, raw, "show Quinoa Salad from Tadka Co 57", view)
        assert len(found["options"]) == 3
        assert (await chat(client, raw, "add it", view))["kind"] == "preview"
        assert snapshot(uid, view)["items"] == [(found["options"][0]["id"], 1)]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_retired_card_wish_and_order_in_other_view_not_new_add(client, monkeypatch, provider_wire, flag):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = raw_actor("Delhi", budget=2000)
    view, other = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        found, before = await issue(client, raw, uid, view)
        did = found["options"][1]["id"]
        for prompt in (f"get me {did}", f"order {did}", f"I want {did}"):
            reply = await chat(client, raw, prompt, other)
            assert reply["kind"] == "clarify", reply
            read_only(reply)
            unchanged(before, snapshot(uid, view))
        explicitly = await chat(client, raw, "add " + did, other)
        assert explicitly["kind"] == "preview", explicitly
        assert snapshot(uid, view)["items"] == [(did, 1)]
