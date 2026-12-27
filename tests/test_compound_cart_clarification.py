"""Actual API/MCP checks of compound refusal and ordinary card follow-up."""
import socket
from uuid import uuid4

import httpx
import pytest

from genie import app as a
from genie import db as d
from genie.cart_actions import compound_clear_edit
from genie.swap_intents import multi_target_replacement
from tests.conftest import bearer
from tests.test_cart_reference_rollout import chat, raw_actor, read_only
from tests.test_contextual_replies import fake_provider  # noqa: F401
from tests.test_visible_chat_scope import say, snapshot


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    hits = []

    def deny(*args, **kwargs):
        hits.append("non-ASGI transport")
        raise AssertionError("External calls forbidden in this test")

    async def deny_async(*args, **kwargs):
        deny()

    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", deny)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", deny_async)
    yield
    assert hits == []


def mode(monkeypatch, flag, provider):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", flag)
    if flag == "off":
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    _, proposal, _ = provider
    proposal.update({
        "mode": "search", "query": "Pani Puri Special", "cuisine": "",
        "restaurant": "Urban Junction 109", "language": "en",
    })


def unchanged(uid, view, before):
    after = snapshot(uid, view)
    assert (after["items"], after["cart_revision"], after["rules"]) == (
        before["items"], before["cart_revision"], before["rules"],
    )
    return after


def no_new_choices(after, response):
    assert response["kind"] == "clarify", response
    assert not response.get("options"), response
    assert not after["chat"].get("result_set")
    assert not after["chat"].get("pending")
    assert not after["chat"].get("clear_request")
    read_only(response)


async def seed(client, raw, uid, view, cap=500):
    shown = await chat(client, raw, f"show Pani Puri Special from Urban Junction 109 under {cap}", view)
    assert [row["id"] for row in shown["options"]] == ["D2721"]
    added = await chat(client, raw, "add 2 D2721", view)
    assert added["kind"] == "preview" and added["cart"]["total"] == 184
    old = snapshot(uid, view)
    assert old["items"] == [("D2721", 2)] and old["rules"]["max_total"] == cap - 1
    return old


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("cap", [250, 500])
async def test_exact_reported_multi_swap_clear_add_and_followup(
    client, monkeypatch, fake_provider, flag, cap,  # noqa: F811
):
    mode(monkeypatch, flag, fake_provider)
    calls, proposal, _ = fake_provider
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        old = await seed(client, raw, uid, view, cap)
        # A model cannot reinterpret either compound as one authorized order.
        proposal.update({"mode": "order", "query": "Pav Bhaji Special", "quantity": 1})
        count = len(calls)
        swap = await chat(client, raw, "actually swap it with 1 pav bhaji special and 1 rasmalai", view)
        assert "one item" in swap["text"] and "restaurant" in swap["text"]
        no_new_choices(unchanged(uid, view, old), swap)
        clear = await chat(client, raw, "clear the cart and add 1 pav bhaji special", view)
        assert "separate actions" in clear["text"]
        assert ("confirm clear" if flag == "full" else "Remove controls") in clear["text"]
        no_new_choices(unchanged(uid, view, old), clear)
        # Both follow-up styles must not inherit the rejected clear or
        # accidentally append the requested dish to the original basket.
        for answer in ("yeah add it", "add it", "confirm clear", "yes"):
            reply = await chat(client, raw, answer, view)
            no_new_choices(unchanged(uid, view, old), reply)
        assert len(calls) == count


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("phrase", [
    "empty my cart and add 1 pav bhaji special",
    "clear cart, add D2716",
    "clear the cart: add 1 pav bhaji special",
    "clear the cart add 1 pav bhaji special",
    "clear the cart please add 1 pav bhaji special",
    "clear the cart, I want 1 pav bhaji special",
    "cart khali kar do phir 1 pav bhaji special chahiye",
    "clear the cart but add 1 pav bhaji special",
    "clear the basket and add 1 pav bhaji special",
    "clear the cart. Add 1 pav bhaji special",
    "clear the cart\nadd 1 pav bhaji special",
    "add 1 pav bhaji special;\nclear the cart",
    "add D2716 then clear the cart",
    "clear the cart aur add D2716",
    "cart khali kar do aur add D2716",
    "कार्ट खाली कर दो और add D2716",
    "clear cart and confirm clear",
])
async def test_compound_clear_variants_remain_read_only(
    client, monkeypatch, fake_provider, flag, phrase,  # noqa: F811
):
    mode(monkeypatch, flag, fake_provider)
    calls, proposal, _ = fake_provider
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        old = await seed(client, raw, uid, view)
        proposal.update({"mode": "order", "query": "Pav Bhaji Special", "quantity": 1})
        count = len(calls)
        reply = await chat(client, raw, phrase, view)
        assert "separate actions" in reply["text"], reply
        no_new_choices(unchanged(uid, view, old), reply)
        # Regression for the otherwise misleading colon/multiline cards:
        # a positive Add continuation cannot append to the un-cleared cart.
        for follow in ("yeah add it", "add it"):
            result = await chat(client, raw, follow, view)
            no_new_choices(unchanged(uid, view, old), result)
        assert len(calls) == count


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("phrase", [
    "swap Pani Puri Special with pav bhaji special and rasmalai",
    "replace D2721 with one Pav Bhaji Special plus one Rasmalai",
    "swap it with 1 D2716 aur 1 D0769",
])
async def test_multi_target_swap_refuses_without_malformed_pending_choice(
    client, monkeypatch, fake_provider, flag, phrase,  # noqa: F811
):
    mode(monkeypatch, flag, fake_provider)
    calls, _, _ = fake_provider
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        old = await seed(client, raw, uid, view)
        count = len(calls)
        reply = await chat(client, raw, phrase, view)
        assert "one item" in reply["text"] and "restaurant" in reply["text"]
        no_new_choices(unchanged(uid, view, old), reply)
        assert len(calls) == count
        # One complete literal same-venue swap remains supported.
        out = await chat(client, raw, "swap D2721 for D2707", view)
        assert out["kind"] == "preview", out
        assert snapshot(uid, view)["items"] == [("D2707", 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("answer", ["yeah add it", "yes, add it", "haan add it", "हाँ add it"])
async def test_affirmative_plus_add_only_selects_fresh_singleton(
    client, monkeypatch, fake_provider, flag, answer,  # noqa: F811
):
    mode(monkeypatch, flag, fake_provider)
    calls, proposal, _ = fake_provider
    raw, uid = raw_actor()
    view, rid = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        found = await chat(client, raw, "show 2 Pani Puri Special from Urban Junction 109 under 250", view)
        assert [r["id"] for r in found["options"]] == ["D2721"]
        assert snapshot(uid, view)["chat"]["result_set"]["quantity"] == 2
        proposal.update({"mode": "order", "query": "Rasmalai", "quantity": 9})
        count = len(calls)
        status, reply = await say(client, raw, answer, view, rid=rid)
        assert status == 200 and reply["kind"] == "preview", reply
        assert reply["cart"]["total"] == 184
        assert snapshot(uid, view)["items"] == [("D2721", 2)]
        assert snapshot(uid, view)["rules"]["max_total"] == 249
        assert len(calls) == count
        assert await say(client, raw, answer, view, rid=rid) == (status, reply)
        assert snapshot(uid, view)["items"] == [("D2721", 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("condition", ["multiple", "foreign", "reset", "revision", "question"])
async def test_affirmative_add_without_current_unique_proof_never_writes(
    client, monkeypatch, fake_provider, flag, condition,  # noqa: F811
):
    mode(monkeypatch, flag, fake_provider)
    calls, _, _ = fake_provider
    raw, uid = raw_actor()
    view, other = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        prompt = "show Pani Puri from Urban Junction 109" if condition == "multiple" else (
            "show Pani Puri Special from Urban Junction 109"
        )
        found = await chat(client, raw, prompt, view)
        assert len(found["options"]) > 1 if condition == "multiple" else len(found["options"]) == 1
        if condition == "reset":
            reset = await client.post("/api/chat/reset", headers=bearer(raw), json={"view_id": view})
            assert reset.status_code == 200
        if condition == "revision":
            changed = await chat(client, raw, "add D2707", other)
            assert changed["kind"] == "preview"
        target_view = other if condition == "foreign" else view
        before = snapshot(uid, target_view)
        count = len(calls)
        text = "yeah add it?" if condition == "question" else "yeah add it"
        reply = await chat(client, raw, text, target_view)
        assert reply["kind"] == "clarify", reply
        read_only(reply)
        unchanged(uid, target_view, before)
        assert len(calls) == count


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_literal_compound_preserves_actual_new_allergy_declaration(
    client, monkeypatch, fake_provider, flag,  # noqa: F811
):
    mode(monkeypatch, flag, fake_provider)
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        old = await seed(client, raw, uid, view)
        reply = await chat(client, raw, "clear my cart and add D2716, I am allergic to dairy", view)
        no_new_choices(snapshot(uid, view), reply)
        after = snapshot(uid, view)
        assert after["items"] == old["items"]
        assert after["rules"]["max_total"] == old["rules"]["max_total"]
        assert "dairy" in after["rules"]["allergens"]
        assert not after["chat"].get("unverified_restrictions")


@pytest.mark.asyncio
async def test_full_confirm_clear_is_separate_one_shot_and_preserves_policy(client, monkeypatch, fake_provider):  # noqa: F811
    mode(monkeypatch, "full", fake_provider)
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        old = await seed(client, raw, uid, view)
        start = await chat(client, raw, "clear the cart", view)
        assert "confirm clear" in start["text"]
        assert unchanged(uid, view, old)["chat"]["clear_request"]
        blocked = await chat(client, raw, "clear the cart and add 1 pav bhaji special", view)
        no_new_choices(unchanged(uid, view, old), blocked)
        stale = await chat(client, raw, "confirm clear", view)
        no_new_choices(unchanged(uid, view, old), stale)
        await chat(client, raw, "clear the cart items", view)
        declined = await chat(client, raw, "yes", view)
        no_new_choices(unchanged(uid, view, old), declined)
        assert (await chat(client, raw, "clear the cart", view))["kind"] == "clarify"
        clear = await chat(client, raw, "confirm clear", view)
        assert clear["kind"] == "cart" and not clear["cart"]["items"]
        after = snapshot(uid, view)
        assert after["items"] == [] and after["rules"] == old["rules"]
        assert after["cart_revision"] == old["cart_revision"] + 1
        # No auto-queued add is authorized by clear or a bare approval.
        final = await chat(client, raw, "yeah add it", view)
        no_new_choices(unchanged(uid, view, after), final)


@pytest.mark.parametrize("plain", [
    "clear the cart", "clear the cart items", "clear cart please",
    "empty my cart please", "clear my basket", "clear cart thanks",
    "add one D2721 and make it two", "show pav bhaji and rasmalai",
])
def test_clear_detector_does_not_reclassify_existing_single_actions(plain):
    assert not compound_clear_edit(plain)


def test_literal_catalogue_dish_with_and_remains_one_replacement():
    rows = {"D9999": {"name": "Fish and Chips", "restaurant_id": "R001"}}
    restaurants = {"R001": {"name": "Synthetic Cafe"}}
    assert not multi_target_replacement("Fish and Chips", rows, restaurants)
    assert not multi_target_replacement("Fish and Chips from Synthetic Cafe", rows, restaurants)
    assert multi_target_replacement("1 Fish and Chips and 1 Rasmalai", rows, restaurants)


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_new_add_alias_does_not_widen_checkout_confirmation(client, monkeypatch, fake_provider, flag):  # noqa: F811
    mode(monkeypatch, flag, fake_provider)
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        old = await seed(client, raw, uid, view)
        # The screenshot's conversational order-confirmation alias is not
        # an explicit Add, and must not gain any order redemption authority.
        answer = await chat(client, raw, "yea go ahead", view)
        read_only(answer)
        assert answer["kind"] == "clarify"
        unchanged(uid, view, old)
        with d.transaction(False) as db:
            assert db.scalar(d.select(d.func.count()).select_from(d.Order)) == 0
