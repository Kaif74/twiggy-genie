"""Actual graph/API polite and repair Add regressions, no real checkout."""
from uuid import uuid4

import pytest

from genie import app as a
from genie import db as d
from genie.cart_actions import literal_add_clause
from tests.conftest import bearer
from tests.test_cart_reference_rollout import chat, raw_actor, read_only
from tests.test_verified_quantity_target_fence import mode, provider_wire, unchanged  # noqa: F401
from tests.test_visible_chat_scope import say, snapshot

LARGE = "show Vada Pav Large from Dosa Cafe 21"
MANY = "show Vada Pav from Dosa Cafe 21"
REPAIR = "nothing just add the Vada Pav large from dosa Cafe 21"


async def cards(client, raw, view, many=False, count=1, ceiling=None):
    prompt = MANY if many else LARGE
    if count != 1:
        prompt = prompt.replace("show ", f"show {count} ", 1)
    if ceiling is not None:
        prompt += f" under {ceiling}"
    reply = await chat(client, raw, prompt, view)
    assert reply["kind"] == "options", reply
    if many:
        assert len(reply["options"]) > 1
    else:
        assert [r["id"] for r in reply["options"]] == ["D0515"]
    return reply


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("state", ["current", "retired", "fresh"])
async def test_explicit_named_repair_grounds_current_or_complete_fresh_command(
    client, monkeypatch, provider_wire, flag, state,  # noqa: F811
):
    mode(monkeypatch, flag)
    calls, _ = provider_wire
    raw, uid = raw_actor("Delhi")
    view, rid = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        if state != "fresh":
            await cards(client, raw, view)
        if state == "retired":
            assert (await chat(client, raw, "nothing", view))["kind"] == "clarify"
            assert snapshot(uid, view)["chat"].get("result_set") is None
        count = len(calls)
        status, reply = await say(client, raw, REPAIR, view, rid=rid)
        assert status == 200 and reply["kind"] == "preview", reply
        assert reply["cart"]["total"] == 138
        after = snapshot(uid, view)
        assert after["items"] == [("D0515", 1)]
        assert after["cart_revision"] == 1
        # The hostile synthetic model cannot change or delay the exact
        # Add. Current selection and a fully grounded fresh exact command
        # need no new inference from it.
        assert len(calls) == count
        assert await say(client, raw, REPAIR, view, rid=rid) == (status, reply)
        assert snapshot(uid, view)["items"] == after["items"]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize(("phrase", "quantity"), [
    ("only add it", 1), ("just add it", 1), ("add it please", 1),
    ("haan bas add it", 1), ("okay just add this", 1), ("okay just add two of it", 2),
    ("haan isko add kar do", 1), ("हाँ इसे जोड़ दो", 1),
    ("ye wala add kar do", 1), ("यह वाला जोड़ दो", 1),
    ("nothing, just add it", 1),
    ("actually just add 2 Vada Pav (Large) from Dosa Cafe 21", 2),
])
async def test_positive_literal_adds_reuse_exact_singleton(
    client, monkeypatch, provider_wire, flag, phrase, quantity,  # noqa: F811
):
    mode(monkeypatch, flag)
    calls, _ = provider_wire
    raw, uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await cards(client, raw, view)
        count = len(calls)
        reply = await chat(client, raw, phrase, view)
        assert reply["kind"] == "preview" and reply["cart"]["total"] == 138 * quantity, reply
        assert snapshot(uid, view)["items"] == [("D0515", quantity)]
        assert len(calls) == count


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize(("phrase", "count"), [
    ("yes please add this", 1),
    ("only add it", 1),
    ("ye wala add kar do", 1),
    ("okay just add two of them", 2),
])
async def test_ambiguous_explicit_add_retains_frozen_count_and_current_question(
    client, monkeypatch, provider_wire, flag, phrase, count,  # noqa: F811
):
    mode(monkeypatch, flag)
    calls, _ = provider_wire
    raw, uid = raw_actor("Delhi")
    view, rid = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        shown = await cards(client, raw, view, many=True)
        before = snapshot(uid, view)
        first = await chat(client, raw, phrase, view)
        assert first["kind"] == "clarify" and not first.get("options"), first
        read_only(first)
        after = snapshot(uid, view)
        unchanged(before, after)
        proof = after["chat"]["pending"]
        assert proof["kind"] == "card_choice" and proof["quantity"] == count
        assert proof["proof"]["options"] == [row["id"] for row in shown["options"]]
        assert proof["proof"]["id"] == shown["result_set"]["id"]
        assert not after["chat"].get("result_set")
        selected = shown["options"][1]
        call_count = len(calls)
        status, reply = await say(client, raw, "second option", view, rid=rid)
        assert status == 200 and reply["kind"] == "preview", reply
        assert reply["cart"]["total"] == selected["price"] * count
        assert snapshot(uid, view)["items"] == [(selected["id"], count)]
        assert len(calls) == call_count
        assert await say(client, raw, "second option", view, rid=rid) == (status, reply)


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_default_count_inherits_two_actually_displayed(client, monkeypatch, provider_wire, flag):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        shown = await cards(client, raw, view, many=True, count=2)
        assert snapshot(uid, view)["chat"]["result_set"]["quantity"] == 2
        clarified = await chat(client, raw, "just add this", view)
        assert clarified["kind"] == "clarify"
        pending = snapshot(uid, view)["chat"]["pending"]
        assert pending["kind"] == "card_choice" and pending["quantity"] == 2
        answer = await chat(client, raw, "पहला वाला", view)
        assert answer["kind"] == "preview", answer
        assert snapshot(uid, view)["items"] == [(shown["options"][0]["id"], 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("interruption", ["yes", "no", "reset", "revision", "foreign"])
async def test_default_count_choice_never_leaks_after_interruption(
    client, monkeypatch, provider_wire, flag, interruption,  # noqa: F811
):
    mode(monkeypatch, flag)
    raw, uid = raw_actor("Delhi")
    view, other = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        shown = await cards(client, raw, view, many=True)
        assert (await chat(client, raw, "yes please add this", view))["kind"] == "clarify"
        assert snapshot(uid, view)["chat"]["pending"]["kind"] == "card_choice"
        if interruption in ("yes", "no"):
            await chat(client, raw, interruption, view)
        elif interruption == "reset":
            reset = await client.post("/api/chat/reset", headers=bearer(raw), json={"view_id": view})
            assert reset.status_code == 200
        elif interruption == "revision":
            assert (await chat(client, raw, "add " + shown["options"][0]["id"], other))["kind"] == "preview"
        target = other if interruption == "foreign" else view
        before = snapshot(uid, target)
        stale = await chat(client, raw, "second option", target)
        assert stale["kind"] == "clarify", stale
        read_only(stale)
        unchanged(before, snapshot(uid, target))
        stale_code = await chat(client, raw, shown["options"][1]["id"], target)
        assert stale_code["kind"] == "clarify", stale_code
        read_only(stale_code)
        unchanged(before, snapshot(uid, target))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("phrase", [
    "nothing just don't add this",
    "only add it or choose something else",
    "if I say nothing just add the Vada Pav Large from Dosa Cafe 21",
    "nothing just add it and then remove it",
    "okay just add this?",
    "हाँ इसे मत जोड़ो",
    "actually just add 2 Vada Pav (Large) from Dosa Cafe21",
])
async def test_repair_add_never_authorizes_negative_conditional_question_or_wrong_venue(
    client, monkeypatch, provider_wire, flag, phrase,  # noqa: F811
):
    mode(monkeypatch, flag)
    raw, uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await cards(client, raw, view)
        before = snapshot(uid, view)
        reply = await chat(client, raw, phrase, view)
        read_only(reply)
        after = snapshot(uid, view)
        assert after["items"] == before["items"] == []
        assert after["cart_revision"] == before["cart_revision"]
        assert (after["chat"].get("pending") or {}).get("kind") != "checkout_first"


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_fresh_named_repair_requires_unique_venue_and_keeps_existing_filters(
    client, monkeypatch, provider_wire, flag,  # noqa: F811
):
    mode(monkeypatch, flag)
    raw, uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        for phrase in (
            "nothing just add Vada Pav from Dosa Cafe 21",
            "nothing just add Vada Pav Large",
            "nothing just add Vada Pav Large from Dosa Cafe21",
        ):
            before = snapshot(uid, view)
            reply = await chat(client, raw, phrase, view)
            assert reply["kind"] == "clarify", reply
            read_only(reply)
            unchanged(before, snapshot(uid, view))
        # An unsuccessful low-price browse leaves no current selectable
        # proof; repair cannot silently waive its earlier price filter.
        miss = await chat(client, raw, "show Vada Pav Large from Dosa Cafe 21 under 100", view)
        assert miss["kind"] == "no_match" and not miss.get("options")
        before = snapshot(uid, view)
        reply = await chat(client, raw, REPAIR, view)
        assert reply["kind"] in ("clarify", "no_match", "blocked"), reply
        read_only(reply)
        unchanged(before, snapshot(uid, view))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_current_repair_keeps_visible_total_cap(client, monkeypatch, provider_wire, flag):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await cards(client, raw, view, ceiling=200)
        before = snapshot(uid, view)
        reply = await chat(client, raw, "nothing just add two of it", view)
        assert reply["kind"] == "clarify" and "₹276" in reply["text"], reply
        read_only(reply)
        unchanged(before, snapshot(uid, view))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_explicit_repair_is_a_fresh_cart_add_not_checkout_alias(
    client, monkeypatch, provider_wire, flag,  # noqa: F811
):
    mode(monkeypatch, flag)
    raw, uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        assert (await chat(client, raw, "add D0515", view))["kind"] == "preview"
        old = snapshot(uid, view)
        # A fully named complete new Add is deliberate, no stale hidden
        # pronoun: it edits the basket, and issues a new preview, not order.
        reply = await chat(client, raw, REPAIR, view)
        assert reply["kind"] == "preview"
        assert snapshot(uid, view)["items"] == [("D0515", 2)]
        assert snapshot(uid, view)["cart_revision"] == old["cart_revision"] + 1
        unchanged_before = snapshot(uid, view)
        # A new Add alias has no visible referent after the preview and
        # cannot serve as checkout consent, irrespective of the separate
        # policy for literal checkout-confirmation aliases.
        no_order = await chat(client, raw, "okay just add this", view)
        assert no_order["kind"] == "clarify"
        read_only(no_order)
        unchanged(unchanged_before, snapshot(uid, view))
        with d.transaction(False) as db:
            assert db.scalar(d.select(d.func.count()).select_from(d.Order)) == 0


@pytest.mark.parametrize("phrase", [
    "nothing", "no change", "same", "okay", "if I say only add it",
    "don't add it", "nothing just don't add it", "हाँ इसे मत जोड़ो",
    "isko 2 kardo", "इसको तीन कर दो",
])
def test_only_literal_positive_adds_enter_repair_boundary(phrase):
    assert literal_add_clause(phrase) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_exact_reported_spicy_venue_narrow_and_affirmative_transcript(
    client, monkeypatch, provider_wire, flag,  # noqa: F811
):
    mode(monkeypatch, flag)
    calls, _ = provider_wire
    raw, uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        spicy = await chat(client, raw, "spicy hai kya", view)
        assert spicy["kind"] == "options" and spicy["options"]
        assert all(card["spice_level"] >= 4 for card in spicy["options"])
        read_only(spicy)
        variants = await chat(client, raw, "Vada Pav from dosa Cafe 21", view)
        assert variants["kind"] == "options" and len(variants["options"]) > 1
        assert all("vada pav" in card["name"].casefold() and card["restaurant"] == "Dosa Cafe 21"
                   for card in variants["options"])
        read_only(variants)
        narrow = await chat(client, raw, "can we do Vada Pav large from dosa Cafe 21", view)
        assert [row["id"] for row in narrow["options"]] == ["D0515"]
        read_only(narrow)
        assert not snapshot(uid, view)["items"]
        count = len(calls)
        selected = await chat(client, raw, "yes please add this", view)
        assert selected["kind"] == "preview" and selected["cart"]["total"] == 138
        assert snapshot(uid, view)["items"] == [("D0515", 1)]
        assert len(calls) == count


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_fresh_repair_does_not_silently_waive_retained_cuisine_filter(
    client, monkeypatch, provider_wire, flag,  # noqa: F811
):
    mode(monkeypatch, flag)
    raw, uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        desserts = await chat(client, raw, "show desserts", view)
        assert desserts["kind"] == "options", desserts
        assert (await chat(client, raw, "hmm okay", view))["kind"] == "clarify"
        before = snapshot(uid, view)
        assert before["chat"].get("result_set") is None
        assert before["chat"]["browse_context"]["cuisine"] == "Desserts"
        answer = await chat(client, raw, REPAIR, view)
        assert answer["kind"] == "clarify", answer
        read_only(answer)
        after = snapshot(uid, view)
        unchanged(before, after)
        assert after["chat"]["browse_context"]["cuisine"] == "Desserts"
