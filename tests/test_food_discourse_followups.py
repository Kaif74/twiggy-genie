"""Punctuationless Add repairs and exact non-food cancellation/price clauses."""
from uuid import uuid4

import pytest

from genie import app as a
from genie.intent import food_declaration
from tests.test_cart_reference_rollout import chat, raw_actor, read_only
from tests.test_food_declarations import add, basket, no_orders, quote, rules
from tests.test_literal_add_repair import cards
from tests.test_order_chat import snapshot as receipt_snapshot
from tests.test_owned_history import seed
from tests.test_smoke_memory_fixes import no_network_or_orders  # noqa: F401
from tests.test_verified_quantity_target_fence import mode, provider_wire  # noqa: F401
from tests.test_visible_chat_scope import snapshot

MODES = ["off", "verified", "full"]


@pytest.mark.parametrize("phrase", [
    "no change just add it",
    "no changes just add it",
    "no change bas add it",
    "no change just don't add it",
    "no change just add it?",
    "no change, just add it",
    "no change",
    "Cancel my order, no wait!",
    "could you cancel my order? no, keep it",
    "Yes, please place it if it is free",
    "Place it only if it's free",
    "Order it if delivery is free",
    "Order it if the meal is free",
    "Place it only if free delivery",
    "Place it if delivery free",
    "No, Yes please place it",
    "No Yes please place it",
    "No, yeah place it",
    "No, yep please place it",
    "No, do not cancel my order",
])
def test_exact_discourse_not_an_ingredient(phrase):
    declaration = food_declaration(phrase)
    assert not declaration.allergens and not declaration.unknown


@pytest.mark.parametrize("phrase, known, unknown", [
    ("No change just add it, I am allergic to peanuts", {"peanut"}, set()),
    ("No change just add it and no peanuts", {"peanut"}, set()),
    ("No change just add it, no sesame", set(), {"sesame"}),
    ("No change just add it, I am allergic to change", set(), {"change"}),
    ("No change and sesame", set(), {"change", "sesame"}),
    ("No change sesame", set(), {"change sesame"}),
    ("I am allergic to change", set(), {"change"}),
    ("Cancel my order, no wait! I am allergic to peanuts", {"peanut"}, set()),
    ("No wait and no sesame", set(), {"sesame"}),
    ("No, do not cancel my order, no sesame", set(), {"sesame"}),
    ("No peanuts, yes please place it", {"peanut"}, set()),
    ("No, yes please place it; I am allergic to peanuts", {"peanut"}, set()),
    ("I am allergic to yes, yes please place it", set(), {"yes"}),
    ("I am allergic to wait", set(), {"wait"}),
    ("Yes, please place it if it is free, I am allergic to peanuts", {"peanut"}, set()),
    ("Yes, please place it if it is dairy-free", {"dairy"}, set()),
    ("Yes, please place it if peanut-free", {"peanut"}, set()),
    ("Yes, please place it if gluten-free", {"gluten"}, set()),
    ("Yes, please place it if it is free of sesame", set(), {"sesame", "is-free"}),
    ("Yes, please place it if it is free from peanuts", {"peanut"}, {"is-free"}),
])
def test_real_and_unverified_food_scope_preserved(phrase, known, unknown):
    declaration = food_declaration(phrase)
    assert declaration.allergens == known and declaration.unknown == unknown


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", MODES)
@pytest.mark.parametrize("phrase", [
    "no change just add it",
    "no changes just add it",
    "no change bas add it",
])
async def test_unpunctuated_repair_uses_exact_card_without_false_hold(
    client, monkeypatch, provider_wire, flag, phrase,  # noqa: F811
):
    mode(monkeypatch, flag)
    calls, _ = provider_wire
    raw, uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "I am allergic to dairy", view)
        policy = rules(raw).copy()
        await cards(client, raw, view)
        count = len(calls)
        reply = await chat(client, raw, phrase, view)
        assert reply["kind"] == "preview" and reply["cart"]["total"] == 138
        assert len(calls) == count
        assert snapshot(uid, view)["items"] == [("D0515", 1)]
        assert rules(raw) == policy
        assert (await quote(client, raw)).status_code == 200
        await no_orders(client, raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", MODES)
@pytest.mark.parametrize("phrase", [
    "no change",
    "No change just don't add it",
    "No change just add it?",
    "No change just add it if I ask you later",
    "If I say no change just add it",
])
async def test_declined_question_hypothetical_repairs_do_not_add(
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
        if not phrase.startswith("If I say"):
            assert not after["rules"].get("unverified_food_names")
        await no_orders(client, raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", MODES)
@pytest.mark.parametrize("phrase, known, unknown", [
    ("No change just add it, I am allergic to peanuts", {"peanut"}, set()),
    ("No change just add it, no sesame", set(), {"sesame"}),
    ("No change and sesame", set(), {"change", "sesame"}),
])
async def test_repair_scope_never_bypasses_real_or_unverified_restrictions(
    client, monkeypatch, provider_wire, flag, phrase, known, unknown,  # noqa: F811
):
    mode(monkeypatch, flag)
    raw, _uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        assert (await add(client, raw, "D0515")).status_code == 200
        before = await basket(client, raw)
        await cards(client, raw, view)
        reply = await chat(client, raw, phrase, view)
        read_only(reply)
        policy = rules(raw)
        assert set(policy.get("allergens", [])) == known
        assert set(policy.get("unverified_food_names", [])) == unknown
        assert (await basket(client, raw))["items"] == before["items"]
        assert (await quote(client, raw)).status_code == 409
        await no_orders(client, raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", MODES)
async def test_cancel_tail_declines_without_food_policy_or_receipt_change(
    client, monkeypatch, provider_wire, flag,  # noqa: F811
):
    mode(monkeypatch, flag)
    raw, uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        seed(uid, ["D0515"], age=60000, speed=.001)
        await chat(client, raw, "I am allergic to dairy", view)
        before = receipt_snapshot(raw)
        for phrase in ("could you cancel my order? no, keep it", "Cancel my order, no wait!",
                       "No, do not cancel my order"):
            reply = await chat(client, raw, phrase, view)
            read_only(reply)
            assert receipt_snapshot(raw) == before
        reply = await chat(client, raw, "Cancel my order, no wait! I am allergic to peanuts", view)
        assert receipt_snapshot(raw)["orders"] == before["orders"]
        assert set(rules(raw)["allergens"]) == {"dairy", "peanut"}
        assert not rules(raw).get("unverified_food_names")


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", MODES)
@pytest.mark.parametrize("phrase", [
    "Yes, please place it if it is free",
    "Place it only if it's free",
    "No, Yes please place it",
    "No Yes please place it",
    "No, yeah place it",
    "No, yep please place it",
    "No, yes please place it if delivery is free",
])
async def test_conditional_price_is_not_consent_or_unverified_ingredient(
    client, monkeypatch, provider_wire, flag, phrase,  # noqa: F811
):
    mode(monkeypatch, flag)
    raw, _uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "I am allergic to dairy", view)
        assert (await chat(client, raw, "add D0515", view))["kind"] == "preview"
        before = receipt_snapshot(raw)
        reply = await chat(client, raw, phrase, view)
        read_only(reply)
        after = receipt_snapshot(raw)
        # Denying invalid consent may revoke a pending capability, but may
        # not change the basket, restrictions, receipt history or place an order.
        before_receipts = before.pop("receipts")
        after_receipts = after.pop("receipts")
        assert after == before
        assert not before_receipts - after_receipts
        delta = after_receipts - before_receipts
        assert not delta or delta == {"revoke_chat_capability": 1}
        await no_orders(client, raw)
        assert (await quote(client, raw)).status_code == 200
