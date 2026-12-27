"""Actual visible checkout approval scope, no provider or real order calls."""

from uuid import uuid4

import pytest

from genie import app as a
from genie import chat_replay as replay
from genie import db as d
from genie.checkout_intents import checkout_alias, checkout_statement
from tests.conftest import bearer
from tests.test_api_mcp import web_user
from tests.test_chat_replay import chat as legacy_chat
from tests.test_order_chat import (
    block_external,  # noqa: F401
    fake_mode,
    snapshot,
    speak,
)
from tests.test_owned_history import seed

MODES = ["off", "verified", "full"]
ALIASES = ["Yes, please place it", "haan, order kar do", "हाँ, ऑर्डर कर दो"]
DISH = "D0515"  # Vada Pav (Large), Delhi ₹138


def actor(budget=1500, city="Delhi"):
    raw, _ = web_user(city=city, diet="veg", budget=budget, address=f"12 Test Road, {city} 110001")
    with d.transaction(False) as db:
        return raw, d.identify(db, raw).id


def checked_state(raw):
    state = snapshot(raw)
    return {k: state[k] for k in ("orders", "cart_revision", "cart_rules", "lines")}


def pending(uid, view, cid=None):
    with d.transaction(False) as db:
        chat = db.get(d.Chat, replay.scope_key(uid, cid or uid, view))
        return chat.state.get("pending") if chat else None


async def quote(client, raw, view, *, qty=1, cart=None, dish=DISH):
    reply = await speak(client, raw, f"add {qty} {dish}", view=view, cart=cart)
    assert reply["kind"] == "preview", reply
    return reply


async def deny(client, raw, view, prompt, *, cart=None, require_clarify=True):
    before = checked_state(raw)
    reply = await speak(client, raw, prompt, view=view, cart=cart)
    assert not reply.get("order"), (prompt, reply)
    assert not {"place_order", "add_to_cart", "preview_order", "cancel_order"}.intersection(row["name"] for row in reply["trace"]), (prompt, reply)
    assert checked_state(raw) == before, (prompt, reply)
    if require_clarify:
        assert reply["kind"] in {"clarify", "blocked", "declined", "http_error"}, (prompt, reply)
        assert not reply.get("options"), (prompt, reply)
    return reply


async def cancel_simulated(client, raw, view, oid):
    answer = await speak(client, raw, f"cancel order #{oid}", view=view)
    assert answer["kind"] == "order" and answer["order"]["status"] == "CANCELLED", answer


@pytest.mark.parametrize("text", ALIASES + ["Yes please place it!", "haan order kar do.", "हाँ, ऑर्डर कर दो।"])
def test_alias_exact_positive_statements(text):
    assert checkout_alias(text) == "approve"


@pytest.mark.parametrize("text", [
    "Yes, please place it?", "Yes, please place it for ₹999", "Yes, please place it if it's free",
    '"Yes, please place it"', "don't say yes please place it", "haan, order kar do mat",
    "हाँ, ऑर्डर कर दो?", "Yes, please place it and add D0515",
])
def test_alias_partial_never_authorizes(text):
    assert checkout_alias(text) == "refuse"


@pytest.mark.parametrize("text", ["yes, add it", "yes please add D0515", "yea go ahead", "haan ji", "haan 2 D0515 order kar do", "yes?"])
def test_not_a_new_checkout_alias(text):
    assert checkout_alias(text) is None
    if "?" in text:
        assert checkout_statement(text) == text


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_real_fresh_alias_commits_once_exact_amount(client, monkeypatch, mode):
    calls = fake_mode(monkeypatch, mode)
    monkeypatch.setenv("SIM_SPEED", "0.001")
    async with a.app.router.lifespan_context(a.app):
        for prompt in ALIASES:
            raw, uid = actor()
            view, rid = uuid4().hex, uuid4().hex
            shown = await quote(client, raw, view)
            assert shown["cart"]["total"] == 138
            assert pending(uid, view)["kind"] == "checkout_first"
            count = len(calls)
            placed = await speak(client, raw, prompt, view=view, request_id=rid)
            assert placed["kind"] == "order" and placed["order"]["total"] == 138, placed
            assert [row["name"] for row in placed["trace"]] == ["view_cart", "place_order"]
            assert len(calls) == count
            oid = placed["order"]["order_id"]
            replayed = await speak(client, raw, prompt, view=view, request_id=rid)
            assert replayed == placed
            assert list(snapshot(raw)["orders"]) == [oid]
            await deny(client, raw, view, prompt)
            await cancel_simulated(client, raw, view, oid)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_question_negation_wrong_amount_and_add_never_place(client, monkeypatch, mode):
    calls = fake_mode(monkeypatch, mode)
    async with a.app.router.lifespan_context(a.app):
        for prompt in [
            "yes?", "Yes place it?", "?yes", "confirm order?", "Yes, please place it?", "haan, order kar do?",
            '"Yes, please place it"', "Yes, please place it if it is free", "don't say yes please place it",
            "Yes, please place it for ₹999", "Yes, please place it and add one D0515",
            "हाँ, ऑर्डर कर दो?", "yes, add it", "yes please add it", "yea go ahead", "not now",
        ]:
            raw, uid = actor()
            view = uuid4().hex
            await quote(client, raw, view)
            before = len(calls)
            await deny(client, raw, view, prompt)
            # This is a new turn, not authorization to reuse the rejected quote.
            await deny(client, raw, view, ALIASES[0])
            if checkout_alias(prompt) == "refuse" or prompt in {"yes?", "?yes"}:
                assert len(calls) == before
            assert not pending(uid, view)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_high_value_requires_distinct_second_approval(client, monkeypatch, mode):
    calls = fake_mode(monkeypatch, mode)
    monkeypatch.setenv("SIM_SPEED", "0.001")
    raw, uid = actor(5000)
    view, first_id, second_id = uuid4().hex, uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        shown = await quote(client, raw, view, qty=15)
        assert shown["cart"]["total"] == 2070
        before = checked_state(raw)
        count = len(calls)
        challenge = await speak(client, raw, ALIASES[0], view=view, request_id=first_id)
        assert challenge["kind"] == "second" and challenge["total"] == 2070, challenge
        assert pending(uid, view)["kind"] == "checkout_second" and checked_state(raw) == before
        assert await speak(client, raw, ALIASES[0], view=view, request_id=first_id) == challenge
        assert checked_state(raw) == before
        # A different phrase with the same request ID cannot supply stage two.
        conflict = await speak(client, raw, ALIASES[2], view=view, request_id=first_id)
        assert conflict["http"] == 409 and checked_state(raw) == before, conflict
        await deny(client, raw, uuid4().hex, ALIASES[1])
        assert pending(uid, view)["kind"] == "checkout_second"
        answer = await speak(client, raw, ALIASES[2], view=view, request_id=second_id)
        assert answer["kind"] == "order" and answer["order"]["total"] == 2070, answer
        assert len(calls) == count
        assert await speak(client, raw, ALIASES[2], view=view, request_id=second_id) == answer
        oid = answer["order"]["order_id"]
        assert list(snapshot(raw)["orders"]) == [oid]
        await cancel_simulated(client, raw, view, oid)
        # A question or an unrelated turn cannot consume phase two.
        raw, uid = actor(5000)
        view = uuid4().hex
        await quote(client, raw, view, qty=15)
        assert (await speak(client, raw, ALIASES[1], view=view))["kind"] == "second"
        await deny(client, raw, view, "yes?")
        await deny(client, raw, view, ALIASES[2])


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_view_actor_revision_expiry_and_exact_quote_scope(client, monkeypatch, mode):
    calls = fake_mode(monkeypatch, mode)
    monkeypatch.setenv("SIM_SPEED", "0.001")
    raw, uid = actor()
    view, wrong_view = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await quote(client, raw, view)
        claim = pending(uid, view)
        await deny(client, raw, wrong_view, ALIASES[0])
        outsider, _ = actor()
        await deny(client, outsider, uuid4().hex, ALIASES[1])
        # Artificial corruption of a local chat row must not redeem a real
        # quote issued to a different view, even for the same actor/cart.
        with d.transaction() as db:
            chat = db.get(d.Chat, replay.scope_key(uid, uid, wrong_view))
            chat.state = {**chat.state, "pending": claim}
        await deny(client, raw, wrong_view, ALIASES[2])
        with d.transaction(False) as db:
            assert db.get(d.Preview, d.digest(claim["confirmation_id"])).stage == "first"
        base = len(calls)
        placed = await speak(client, raw, ALIASES[0], view=view)
        assert placed["kind"] == "order" and len(calls) == base
        await cancel_simulated(client, raw, view, placed["order"]["order_id"])
        for stale in ("reset", "revision", "expiry", "amount"):
            raw, uid = actor()
            view = uuid4().hex
            await quote(client, raw, view)
            claim = pending(uid, view)
            if stale == "reset":
                response = await client.post("/api/chat/reset", headers=bearer(raw), json={"view_id": view})
                assert response.status_code == 200
            elif stale == "revision":
                response = await client.post("/api/cart/items", headers=bearer(raw), json={"dish_id": DISH})
                assert response.status_code == 200 and response.json()["ok"]
            else:
                with d.transaction() as db:
                    if stale == "expiry":
                        db.get(d.Preview, d.digest(claim["confirmation_id"])).expires = d.now() - 1
                    else:
                        chat = db.get(d.Chat, replay.scope_key(uid, uid, view))
                        chat.state = {**chat.state, "pending": {**claim, "total": 999}}
            await deny(client, raw, view, ALIASES[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_no_quote_no_budget_read_offer_or_unissued_direct_authority(client, monkeypatch, mode):
    fake_mode(monkeypatch, mode)
    async with a.app.router.lifespan_context(a.app):
        raw, uid = actor()
        view = uuid4().hex
        shown = await speak(client, raw, "show Vada Pav (Large) from Dosa Cafe 21", view=view)
        assert shown["kind"] == "options", shown
        await deny(client, raw, view, ALIASES[0])
        raw, uid = actor(119)
        view = uuid4().hex
        await quote(client, raw, view, dish="D0505")
        challenged = await speak(client, raw, "add D0505", view=view)
        assert challenged["kind"] == "budget" and pending(uid, view)["kind"] == "budget_challenge", challenged
        await deny(client, raw, view, ALIASES[1])
        raw, uid = actor(1200)
        view = uuid4().hex
        monkeypatch.setenv("GENIE_CONVERSATION_MODE", "off")
        await speak(client, raw, "set limit 250", view=view)
        await quote(client, raw, view, dish="D0505")
        offered = await speak(client, raw, "make it three", view=view)
        assert offered["kind"] == "blocked" and pending(uid, view)["kind"] == "read_offer", offered
        monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
        await deny(client, raw, view, ALIASES[2])
        # Current same-cart direct REST quote lacks the scoped chat issuance
        # receipt. A fabricated legacy typed question cannot authorize the alias.
        raw, uid = actor()
        view = uuid4().hex
        added = await client.post("/api/cart/items", headers=bearer(raw), json={"dish_id": DISH})
        assert added.status_code == 200
        p = (await client.post("/api/orders/preview", headers=bearer(raw), json={})).json()
        await speak(client, raw, "view cart", view=view)
        with d.transaction() as db:
            chat = db.get(d.Chat, replay.scope_key(uid, uid, view))
            chat.state = {**chat.state, "pending": {
                "version": 2, "kind": "checkout_first", "actor": uid, "cart": uid,
                "revision": p["revision"], "expires_at": p["expires_at"],
                "confirmation_id": p["confirmation_id"], "total": p["total"],
            }}
        await deny(client, raw, view, ALIASES[0])
        with d.transaction(False) as db:
            assert db.get(d.Preview, d.digest(p["confirmation_id"])).stage == "first"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_host_only_group_confirmation_and_personalization_epoch(client, monkeypatch, mode):
    fake_mode(monkeypatch, mode)
    monkeypatch.setenv("SIM_SPEED", "0.001")
    async with a.app.router.lifespan_context(a.app):
        host, _ = actor()
        guest, _ = actor()
        view = uuid4().hex
        group = (await client.post("/api/groups", headers=bearer(host), json={})).json()
        cid = group["cart_id"]
        joined = await client.post("/api/groups/join", headers=bearer(guest), json={"invite": group["invite"]})
        assert joined.status_code == 200
        await quote(client, host, view, cart=cid)
        with d.transaction(False) as db:
            before_group = db.get(d.Cart, cid).revision
            before_lines = [(r.dish, r.quantity) for r in db.scalars(d.select(d.Line).where(d.Line.cart == cid))]
        await deny(client, guest, uuid4().hex, ALIASES[1], cart=cid)
        with d.transaction(False) as db:
            assert db.get(d.Cart, cid).revision == before_group and not db.get(d.Cart, cid).closed
            assert [(r.dish, r.quantity) for r in db.scalars(d.select(d.Line).where(d.Line.cart == cid))] == before_lines
        assert not snapshot(host)["orders"] and not snapshot(guest)["orders"]
        placed = await speak(client, host, ALIASES[2], view=view, cart=cid)
        assert placed["kind"] == "order" and placed["order"]["total"] == 138, placed
        oid = placed["order"]["order_id"]
        assert list(snapshot(host)["orders"]) == [oid]
        await cancel_simulated(client, host, uuid4().hex, oid)
        # A real history-derived quote has an epoch and exact scope; opting
        # out makes it stale before any new placement alias can consume it.
        raw, uid = actor(5000, city="Bengaluru")
        seed(uid, ["D0001"])
        view = uuid4().hex
        p = await speak(client, raw, "Reorder my last order", view=view)
        assert p["kind"] == "preview", p
        claim = pending(uid, view)
        with d.transaction(False) as db:
            row = db.get(d.Preview, d.digest(claim["confirmation_id"]))
            assert row.snapshot.get("_chat_history_epoch") is not None
        updated = await client.patch("/api/me", headers=bearer(raw), json={"preferences": {"enabled": False}})
        assert updated.status_code == 200
        await deny(client, raw, view, ALIASES[0])
        assert len(snapshot(raw)["orders"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_refused_compound_preserves_explicit_food_declarations(client, monkeypatch, mode):
    calls = fake_mode(monkeypatch, mode)
    async with a.app.router.lifespan_context(a.app):
        for prompt, known, unknown in [
            ("Yes please place it, I am allergic to dairy", ["dairy"], []),
            ("No, don't say yes please place it, I am allergic to dairy", ["dairy"], []),
            ("haan, order kar do, I am allergic to sesame", [], ["sesame"]),
            ("हाँ, ऑर्डर कर दो, I am allergic to peanuts", ["peanut"], []),
            ("Yes please place it, I am not allergic to dairy", [], []),
            ("Yes please place it, I am not allergic to dairy, but I am allergic to peanuts", ["peanut"], []),
        ]:
            raw, uid = actor()
            view = uuid4().hex
            await quote(client, raw, view)
            claim = pending(uid, view)
            before = checked_state(raw)
            i = len(calls)
            refused = await speak(client, raw, prompt, view=view)
            assert refused["kind"] in {"clarify", "blocked", "declined"}, refused
            assert not refused.get("order") and not refused.get("options")
            assert "place_order" not in [x["name"] for x in refused["trace"]]
            after = checked_state(raw)
            assert after["orders"] == before["orders"] and after["lines"] == before["lines"]
            assert after["cart_rules"].get("allergens", []) == known, (prompt, after)
            assert after["cart_rules"].get("unverified_food_names", []) == unknown, (prompt, after)
            if known or unknown:
                assert after["cart_revision"] > before["cart_revision"]
            if unknown:
                assert after["cart_rules"]["unverified_food_restriction"] is True
            assert len(calls) == i
            with d.transaction(False) as db:
                assert db.get(d.Preview, d.digest(claim["confirmation_id"])).stage == "stale"
            # Even a subsequent positive alias cannot redeem the declined quote.
            await deny(client, raw, view, ALIASES[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_new_alias_needs_completed_current_visible_issuance(client, monkeypatch, mode):
    fake_mode(monkeypatch, mode)
    monkeypatch.setenv("SIM_SPEED", "0.001")
    async with a.app.router.lifespan_context(a.app):
        # Legacy canonical words are not removed; newly expanded language
        # cannot approve a quote in a non-view-scoped legacy HTTP chat.
        raw, uid = actor()
        code, shown = await legacy_chat(client, raw, "add D0515")
        assert code == 200 and shown["kind"] == "preview", shown
        before = checked_state(raw)
        code, refused = await legacy_chat(client, raw, ALIASES[0])
        assert code == 200 and refused["kind"] == "clarify", refused
        assert not refused.get("order") and checked_state(raw) == before
        assert (await legacy_chat(client, raw, "review"))[1]["kind"] == "preview"
        code, old_word = await legacy_chat(client, raw, "yes place it")
        assert code == 200 and old_word["kind"] == "order", old_word
        await cancel_simulated(client, raw, uuid4().hex, old_word["order"]["order_id"])
        # Corrupted durable memory must not turn a receipt from an older or
        # interrupted issuer into a fresh visible approval capability.
        for invalid in ("interrupted", "generation", "revision"):
            raw, uid = actor()
            view = uuid4().hex
            await quote(client, raw, view)
            with d.transaction() as db:
                chat = db.get(d.Chat, replay.scope_key(uid, uid, view))
                issuer = db.get(d.ChatRequest, chat.last_id)
                assert issuer.status == "done"
                if invalid == "interrupted":
                    issuer.status = "interrupted"
                elif invalid == "generation":
                    chat.generation += 1
                else:
                    issuer.revision -= 1
            await deny(client, raw, view, ALIASES[0])
