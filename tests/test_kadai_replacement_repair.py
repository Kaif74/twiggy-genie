"""Actual single-operation replacement repairs; scoped cart/quote effects only."""
from uuid import uuid4

import pytest

from genie import app as a
from genie import chat_replay as replay
from genie import db as d
from genie.swap_intents import named_swap, swap_shaped
from tests.conftest import bearer
from tests.test_cart_read_policy import group_for
from tests.test_cart_reference_rollout import chat, raw_actor
from tests.test_contextual_replies import fake_provider  # noqa: F401
from tests.test_named_swap_continuation import mode, no_add_cards, unchanged
from tests.test_visible_chat_scope import choice, say, snapshot

MODES = ["off", "verified", "full"]
OLD, NEW = "D1815", "D1817"
FIRST = "actual swap it with Paneer butter masala special"
REMOVE_ADD = "remove the kadai paneer and add paneer butter masala special"
CART_TO = "kadai paneer in the cart to paneer butter masala special"
CHANGE = "change the Kadai Paneer to Paneer butter masala special"


async def seed(client, raw, view, cap=500):
    assert (await chat(client, raw, f"set limit {cap}", view))["kind"] == "cart"
    shown = await chat(client, raw, "show Kadai Paneer Regular from Tadka Cafe 73", view)
    assert shown["kind"] == "options" and [x["id"] for x in shown["options"]] == [OLD]
    code, preview = await say(client, raw, f"add {OLD}", view, select=choice(shown))
    assert code == 200 and preview["kind"] == "preview" and preview["cart"]["total"] == 272
    return preview


def not_an_order(reply):
    assert not reply.get("order")
    assert "place_order" not in {row["name"] for row in reply["trace"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", MODES)
@pytest.mark.parametrize("prompt", [FIRST, "actually swap it with Paneer butter masala special", CHANGE, CART_TO, REMOVE_ADD,
    "remove one Kadai Paneer and add one Paneer Butter Masala Special", "change it to Paneer Butter Masala Special",
    "actual replace it with Paneer Butter Masala Special", "actual, swap it with Paneer Butter Masala Special",
    "actual swap it with Paneer Butter Masala Special!"])
async def test_exact_cart_repair_uses_one_atomic_swap_and_fresh_quote(client, monkeypatch, fake_provider, flag, prompt):  # noqa: F811
    mode(monkeypatch, flag)
    calls, proposed, _ = fake_provider
    raw, uid = raw_actor(city="Bengaluru", budget=1500)
    view, rid = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        initial = await seed(client, raw, view)
        before = snapshot(uid, view)
        line_id = initial["cart"]["items"][0]["line_id"]
        previous = before["chat"]["pending"]["confirmation_id"]
        # A wrong inference cannot reinterpret the authored replacement.
        proposed.update(mode="order", query="pav bhaji", quantity=99, spend=9999)
        n = len(calls)
        status, reply = await say(client, raw, prompt, view, rid=rid)
        assert status == 200 and reply["kind"] == "preview", reply
        no_add_cards(reply); not_an_order(reply)
        assert len(calls) == n
        assert reply["cart"]["total"] == 409
        assert reply["cart"]["items"][0]["line_id"] == line_id
        after = snapshot(uid, view)
        assert after["items"] == [(NEW, 1)] and after["cart_revision"] == before["cart_revision"] + 1
        assert after["rules"] == before["rules"]
        assert after["chat"]["pending"]["confirmation_id"] != previous
        with d.transaction(False) as db:
            assert db.get(d.Preview, d.digest(previous)).stage == "stale"
        assert await say(client, raw, prompt, view, rid=rid) == (status, reply)
        assert snapshot(uid, view) == after


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", MODES)
async def test_complete_user_repair_loop_even_when_old_plus_new_would_fit(client, monkeypatch, fake_provider, flag):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = raw_actor(city="Bengaluru", budget=1500)
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view, cap=1000)
        reply = await chat(client, raw, FIRST, view)
        assert reply["kind"] == "preview" and reply["cart"]["total"] == 409
        after = snapshot(uid, view)
        assert after["items"] == [(NEW, 1)]
        # Both subsequent correction requests refer to a source no longer in
        # the cart. Neither must publish a new Add offer or duplicate the target.
        for prompt in (REMOVE_ADD, CART_TO, "yeah add it"):
            reply = await chat(client, raw, prompt, view)
            no_add_cards(reply); not_an_order(reply)
            unchanged(after, snapshot(uid, view))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", MODES)
@pytest.mark.parametrize("prompt", [FIRST, REMOVE_ADD, CART_TO, CHANGE])
async def test_replacement_rechecks_hard_budget_without_partial_remove_or_card(client, monkeypatch, flag, prompt):
    mode(monkeypatch, flag)
    raw, uid = raw_actor(city="Bengaluru", budget=1500)
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view, cap=350)
        before = snapshot(uid, view)
        reply = await chat(client, raw, prompt, view)
        assert reply["kind"] in {"blocked", "no_match", "clarify"}
        no_add_cards(reply); not_an_order(reply)
        unchanged(before, snapshot(uid, view))
        response = await chat(client, raw, "yeah add it", view)
        no_add_cards(response); not_an_order(response)
        unchanged(before, snapshot(uid, view))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", MODES)
@pytest.mark.parametrize("prompt", [
    "actual swap it with Paneer Butter Masala Special?",
    "don't actual swap it with Paneer Butter Masala Special",
    "actual swap it with Paneer Butter Masala Special if it is cheaper",
    "actual swap it with Paneer Butter Masala Special and Rasmalai",
    "actual swap it with Paneer Butter Masala Special from Dosa Junction 7",
    "remove Kadai Paneer and add Paneer Butter Masala Special and Rasmalai",
    "remove Kadai Paneer and add 2 Paneer Butter Masala Special",
    "remove Kadai Paneer and add Paneer Butter Masala Special and then add Rasmalai",
    "don't remove Kadai Paneer and add Paneer Butter Masala Special",
    "if I remove Kadai Paneer and add Paneer Butter Masala Special",
    "change Kadai Paneer to Paneer Butter Masala Special if it is cheaper",
    "kadai paneer in the cart to Paneer Butter Masala Special?",
    '"actual swap it with Paneer Butter Masala Special"',
    "actual swap it with PBM Special",
    "remove Kadai Paneer, add Paneer Butter Masala Special",
    "remove Kadai Paneer then add Paneer Butter Masala Special",
    "remove Kadai Paneer plus add Paneer Butter Masala Special",
    "actual swap it with Paneer Butter Masala Special?!",
    "?actual swap it with Paneer Butter Masala Special",
    "actual swap it with Paneer Butter Masala Special？",
    "?change Kadai Paneer to Paneer Butter Masala Special",
    "'change Kadai Paneer to Paneer Butter Masala Special'",
    "remove Kadai Paneer. Add Paneer Butter Masala Special",
    "remove Kadai Paneer\nAdd Paneer Butter Masala Special",
])
async def test_uncertain_cross_venue_or_compound_clauses_never_mutate(client, monkeypatch, flag, prompt):
    mode(monkeypatch, flag)
    raw, uid = raw_actor(city="Bengaluru", budget=1500)
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view, cap=1000)
        before = snapshot(uid, view)
        reply = await chat(client, raw, prompt, view)
        no_add_cards(reply); not_an_order(reply)
        unchanged(before, snapshot(uid, view))
        assert (snapshot(uid, view)["chat"].get("pending") or {}).get("kind") != "checkout_first"


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", MODES)
@pytest.mark.parametrize("condition", ["foreign", "stale", "expired", "reset", "newer_cards", "multi_line"])
async def test_new_pronoun_repair_needs_the_actual_visible_owned_line(client, monkeypatch, flag, condition):
    mode(monkeypatch, flag)
    raw, uid = raw_actor(city="Bengaluru", budget=1500)
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view, cap=1000)
        if condition == "foreign":
            view = uuid4().hex
        elif condition == "reset":
            assert (await client.post("/api/chat/reset", headers=bearer(raw), json={"view_id": view})).status_code == 200
        elif condition == "stale":
            await chat(client, raw, f"add {OLD}", uuid4().hex)
        elif condition == "expired":
            with d.transaction() as db:
                row = db.get(d.Chat, replay.scope_key(uid, uid, view))
                db.get(d.ChatRequest, row.last_id).created = d.now() - 301
        elif condition == "newer_cards":
            assert (await chat(client, raw, "show Paneer Butter Masala Special from Tadka Cafe 73", view))["kind"] == "options"
        else:
            await chat(client, raw, "add D1824", view)
        before = snapshot(uid, view)
        reply = await chat(client, raw, FIRST, view)
        no_add_cards(reply); not_an_order(reply)
        unchanged(before, snapshot(uid, view))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", MODES)
async def test_compound_one_unit_and_ambiguous_named_replacement(client, monkeypatch, flag):
    mode(monkeypatch, flag)
    raw, uid = raw_actor(city="Bengaluru", budget=1500)
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view, cap=1000)
        await chat(client, raw, f"add {OLD}", view)
        before = snapshot(uid, view)
        reply = await chat(client, raw, REMOVE_ADD, view)
        assert reply["kind"] == "clarify"
        no_add_cards(reply); unchanged(before, snapshot(uid, view))
        # Explicit swap preserves quantity2 rather than silently resetting it.
        reply = await chat(client, raw, "swap Kadai Paneer for Paneer Butter Masala Special", view)
        assert reply["kind"] == "preview" and reply["cart"]["total"] == 818
        assert snapshot(uid, view)["items"] == [(NEW, 2)]
        # Explicit named change to a duplicate base asks scoped exact candidate.
        reply = await chat(client, raw, "change Paneer Butter Masala Special to Kadai Paneer", view)
        assert reply["kind"] == "clarify"
        no_add_cards(reply)
        q = snapshot(uid, view)["chat"]["pending"]
        assert q["kind"] == "swap_replacement" and q["stage"] == "dish" and OLD in q["candidates"]
        reply = await chat(client, raw, f"replace with {OLD}", view)
        assert reply["kind"] == "preview" and snapshot(uid, view)["items"] == [(OLD, 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", MODES)
async def test_new_compound_respects_group_ownership_and_actual_food_policy(client, monkeypatch, flag):
    mode(monkeypatch, flag)
    host, huid = raw_actor(city="Bengaluru", budget=1500)
    guest, _guid = raw_actor(city="Bengaluru", budget=1500)
    cid, hv, gv = group_for(host, guest), uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        code, _ = await say(client, host, f"add {OLD}", hv, cid=cid)
        assert code == 200
        before = snapshot(huid, hv, cid)
        code, reply = await say(client, guest, REMOVE_ADD, gv, cid=cid)
        assert code == 200
        no_add_cards(reply); not_an_order(reply)
        unchanged(before, snapshot(huid, hv, cid))
        await say(client, host, "I am allergic to dairy", hv, cid=cid)
        before = snapshot(huid, hv, cid)
        _, reply = await say(client, host, REMOVE_ADD, hv, cid=cid)
        no_add_cards(reply); not_an_order(reply)
        unchanged(before, snapshot(huid, hv, cid))


@pytest.mark.parametrize("prompt", ["change my budget limit to 1000", "change quantity to 2", "change my saved budget to 800", "change the quantity to three",
    "change quantity of Kadai Paneer in the cart to 2", "change Kadai Paneer to 2", "change Kadai Paneer to 500 rupees"])
def test_new_replacement_does_not_capture_budget_or_quantity(prompt):
    assert named_swap(prompt, d.DISH, d.REST) is None
    assert not swap_shaped(prompt, d.DISH, d.REST)


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", MODES)
async def test_compound_recovery_from_rejected_add_retires_the_budget_offer(client, monkeypatch, flag):
    mode(monkeypatch, flag)
    raw, uid = raw_actor(city="Bengaluru", budget=1500)
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view, cap=500)
        old = snapshot(uid, view)
        attempted = await chat(client, raw, f"add {NEW}", view)
        assert attempted["kind"] == "blocked" and "681" in attempted["text"]
        unchanged(old, snapshot(uid, view))
        reply = await chat(client, raw, REMOVE_ADD, view)
        assert reply["kind"] == "preview" and reply["cart"]["total"] == 409
        no_add_cards(reply); not_an_order(reply)
        after = snapshot(uid, view)
        assert after["items"] == [(NEW, 1)] and after["rules"] == old["rules"]
        assert after["cart_revision"] == old["cart_revision"] + 1
        assert after["chat"]["pending"]["kind"] == "checkout_first"


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", MODES)
async def test_typo_direct_prefix_never_authorizes_a_pending_candidate_answer(client, monkeypatch, flag):
    mode(monkeypatch, flag)
    raw, uid = raw_actor(city="Bengaluru", budget=1500)
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, view, cap=1000)
        first = await chat(client, raw, "swap Kadai Paneer for Paneer Butter Masala", view)
        assert first["kind"] == "clarify"
        no_add_cards(first)
        before = snapshot(uid, view)
        assert before["chat"]["pending"]["kind"] == "swap_replacement"
        assert NEW in before["chat"]["pending"]["candidates"]
        for prompt in (f"actual {NEW}?", f"actual {NEW}", f"actual, {NEW}?"):
            denied = await chat(client, raw, prompt, view)
            assert denied["kind"] == "clarify"
            no_add_cards(denied); not_an_order(denied)
            unchanged(before, snapshot(uid, view))
        chosen = await chat(client, raw, f"replace with {NEW}", view)
        assert chosen["kind"] == "preview" and chosen["cart"]["total"] == 409
        assert snapshot(uid, view)["items"] == [(NEW, 1)]
