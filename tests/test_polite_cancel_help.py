"""Polite cancellation asks for an exact, separately issued literal command.

The order receipt is a read only; neither this route nor a generic affirmation
may create a cancellation or checkout authority. Exercise the actual chat API.
"""

from uuid import uuid4

import pytest

from genie import app as a
from genie import db as d
from genie.order_intents import parse_order_request
from tests.conftest import bearer
from tests.test_api_mcp import web_user
from tests.test_order_chat import (
    api_order,
    block_external,  # noqa: F401
    fake_mode,
    order_status,
    snapshot,
    speak,
)

MODES = ("off", "verified", "full", "full_no_provider")
DISH = "D0515"
OTHER = "D0505"


def actor():
    return web_user(city="Delhi", diet="veg", budget=1500)[0]


def mode_config(monkeypatch, mode):
    if mode == "full_no_provider":
        calls = fake_mode(monkeypatch, "off")
        monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
        return calls
    return fake_mode(monkeypatch, mode)


@pytest.mark.parametrize(
    "prompt,target,value,qualifier",
    [
        ("could you cancel my latest order please?", "latest", None, None),
        ("Could you please cancel my order?", "current", None, None),
        ("Would you cancel my last order", "latest", None, None),
        ("Can you cancel this order?", "focus", None, None),
        ("Please can you cancel order #xY_Z-123?", "id", "xY_Z-123", None),
        ("Could you cancel my latest order #xY_Z-123?", "id", "xY_Z-123", "latest"),
        ("Would you cancel that order id xY_Z-123?", "id", "xY_Z-123", "focus"),
        ("Kya aap mera latest order cancel kar sakte hain?", "latest", None, None),
        ("Aap mera order cancel kar sakte ho?", "current", None, None),
        ("kya aap order #xY_Z-123 ko cancel kar sakte hain?", "id", "xY_Z-123", None),
        ("क्या आप मेरा आखिरी ऑर्डर रद्द कर सकते हैं?", "latest", None, None),
        ("क्या आप मेरा ऑर्डर रद्द कर सकती हैं?", "current", None, None),
        ("क्या आप ऑर्डर #xY_Z-123 को रद्द कर सकते हैं?", "id", "xY_Z-123", None),
    ],
)
def test_help_admits_only_a_typed_read(prompt, target, value, qualifier):
    request = parse_order_request(prompt, context=True)
    assert (request.operation, request.target, request.value, request.qualifier) == (
        "cancel_help", target, value, qualifier,
    )


NEGATIVE_PROMPTS = [
    "Can I cancel my order?",
    "could you cancel my order if it is late?",
    "if you can cancel my order, let me know",
    "would you cancel my order tomorrow?",
    "could you not cancel my latest order?",
    "could you cancel my order, actually don't",
    "could you cancel my order and add Vada Pav?",
    "could you cancel my order tracking?",
    "could you cancel my order notifications?",
    "could you cancel my order? no, keep it",
    'He said "could you cancel my order"',
    "could you cancel my friend's latest order?",
    "could you cancel this latest order?",
    "could you cancel order #first and #second?",
    "could you cancel order #?",
    "kya aap mera order cancel kar sakte hain agar late ho?",
    "kya aap mera order cancel nahi kar sakte hain?",
    "क्या आप मेरा ऑर्डर रद्द कर सकते हैं अगर देर हो?",
    "क्या आप मेरा ऑर्डर रद्द नहीं कर सकते हैं?",
    "Please don't cancel my order",
]


@pytest.mark.parametrize("prompt", NEGATIVE_PROMPTS)
def test_out_of_scope_never_gets_a_guided_or_actual_cancellation(prompt):
    parsed = parse_order_request(prompt, context=True)
    assert parsed is not None and parsed.operation == "clarify", (prompt, parsed)


async def offer(client, raw, view, prompt, oid, calls, *, cart=None):
    before = snapshot(raw)
    old_calls = len(calls)
    out = await speak(client, raw, prompt, view=view, cart=cart)
    assert out["http"] == 200 and out["kind"] == "order", (prompt, out)
    assert [x["name"] for x in out["trace"]] == ["track_order"], (prompt, out)
    assert not out.get("options") and snapshot(raw) == before, (prompt, out)
    assert len(calls) == old_calls, (prompt, out)
    receipt = out["order"]
    assert receipt["order_id"] == oid and receipt["status"] == order_status(oid)
    assert (f"cancel order #{oid}" in out["text"]) is receipt["can_cancel"], (prompt, out)
    assert not any(f"cancel order #{other}" in out["text"] for other in before["orders"] if other != oid)
    return out


async def no_offer(client, raw, view, prompt, calls, *, cart=None):
    before = snapshot(raw)
    old_calls = len(calls)
    out = await speak(client, raw, prompt, view=view, cart=cart)
    assert out["http"] == 200 and out["kind"] in {"clarify", "blocked", "declined"}, (prompt, out)
    assert not out.get("order") and not out.get("options") and snapshot(raw) == before, (prompt, out)
    assert len(calls) == old_calls, (prompt, out)
    assert not {"cancel_order", "track_order", "place_order", "preview_order", "add_to_cart"}.intersection(
        x["name"] for x in out["trace"]
    ), (prompt, out)
    assert "cancel order #" not in out["text"], (prompt, out)
    return out


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_actual_polite_request_then_exact_command_only(client, monkeypatch, mode):
    calls = mode_config(monkeypatch, mode)
    raw, view = actor(), uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        # The current conversation already has an order receipt; this matches the
        # user's end-to-end checkout followed by a natural cancellation request.
        quote = await speak(client, raw, f"add {DISH}", view=view)
        assert quote["kind"] == "preview"
        placed = await speak(client, raw, "yes", view=view)
        oid = placed["order"]["order_id"]
        with d.transaction() as db:
            row = db.get(d.Order, oid)
            row.speed = 0.001
            row.created = d.now() - 20_000
        assert order_status(oid) == "ACCEPTED"
        for prompt in (
            "could you cancel my latest order please?",
            "Can you cancel my order?",
            "Would you cancel this order?",
            f"Could you cancel order #{oid}?",
            "kya aap mera latest order cancel kar sakte hain?",
            "क्या आप मेरा आखिरी ऑर्डर रद्द कर सकते हैं?",
        ):
            await offer(client, raw, view, prompt, oid, calls)
        # No pending financial action or cancellation may be inferred from yes.
        before = snapshot(raw)
        yes = await speak(client, raw, "yes", view=view)
        assert snapshot(raw) == before and not yes.get("order"), yes
        assert not {"cancel_order", "place_order"}.intersection(x["name"] for x in yes["trace"])
        # Only the user-issued exact canonical command can cancel.
        cancelled = await speak(client, raw, f"cancel order #{oid}", view=view)
        assert cancelled["order"]["order_id"] == oid
        assert [x["name"] for x in cancelled["trace"]] == ["cancel_order"]
        assert order_status(oid) == "CANCELLED"
        terminal = await offer(client, raw, view, "could you cancel my latest order please?", oid, calls)
        assert terminal["order"]["can_cancel"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_owned_target_scope_terminal_state_and_refusal(client, monkeypatch, mode):
    calls = mode_config(monkeypatch, mode)
    raw, outsider, view = actor(), actor(), uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        old = await api_order(client, raw, DISH, age=30_000)
        latest = await api_order(client, raw, OTHER, age=20_000)
        foreign = await api_order(client, outsider, DISH)
        foreign_before = snapshot(outsider)
        await no_offer(client, raw, view, "could you cancel my order?", calls)
        await no_offer(client, raw, view, "could you cancel this order?", calls)
        # Own explicit ID, no fuzzy/latest fallback, then explicit latest beats old focus.
        await offer(client, raw, view, f"could you cancel order #{old}?", old, calls)
        await offer(client, raw, view, "can you cancel this order?", old, calls)
        await offer(client, raw, view, "could you cancel my latest order please?", latest, calls)
        for prompt in (
            f"could you cancel my latest order #{old}?",
            f"could you cancel this order #{old}?",
            f"could you cancel order #{foreign}?",
            "could you cancel order #missing-id?",
        ):
            await no_offer(client, raw, view, prompt, calls)
        assert snapshot(outsider) == foreign_before
        for age,state in ((60_000, "PREPARING"), (160_000, "DELIVERED")):
            with d.transaction() as db:
                row = db.get(d.Order, latest)
                row.created = d.now() - age
            assert order_status(latest) == state
            out = await offer(client, raw, view, f"could you cancel order #{latest}?", latest, calls)
            assert out["order"]["can_cancel"] is False
        # Exact canonical command remains governed by current commerce state.
        before = snapshot(raw)
        result = await speak(client, raw, f"cancel order #{latest}", view=view)
        assert result["kind"] == "blocked" and snapshot(raw)["orders"] == before["orders"], result
        empty = actor()
        await no_offer(client, empty, uuid4().hex, "could you cancel my latest order please?", calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_negative_modal_requests_never_read_or_write(client, monkeypatch, mode):
    # A separate fixture keeps this intentional bounded regression below the
    # normal per-user chat-rate limit; do not disable or bypass the limiter.
    calls = mode_config(monkeypatch, mode)
    raw, view = actor(), uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await api_order(client, raw, DISH)
        for text in NEGATIVE_PROMPTS:
            await no_offer(client, raw, view, text, calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_cancellation_help_retires_checkout_approval(client, monkeypatch, mode):
    calls = mode_config(monkeypatch, mode)
    raw, view = actor(), uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        existing = await api_order(client, raw, DISH)
        preview = await speak(client, raw, f"add {OTHER}", view=view)
        assert preview["kind"] == "preview", preview
        before = snapshot(raw)
        before_calls = len(calls)
        result = await speak(client, raw, "could you cancel my latest order please?", view=view)
        assert len(calls) == before_calls
        assert result["order"]["order_id"] == existing and f"cancel order #{existing}" in result["text"]
        assert [x["name"] for x in result["trace"] if x["name"] != "revoke_chat_capability"] == ["track_order"]
        after = snapshot(raw)
        assert all(after[k] == before[k] for k in ("orders", "lines", "cart_revision", "cart_rules"))
        assert not (after["receipts"] - before["receipts"]).keys() - {"revoke_chat_capability"}
        out = await speak(client, raw, "yes", view=view)
        final = snapshot(raw)
        assert not out.get("order") and all(final[k] == after[k] for k in ("orders", "lines", "cart_revision", "cart_rules")), out
        assert not {"place_order", "cancel_order"}.intersection(x["name"] for x in out["trace"]), out
        # The actual remaining cart can be reviewed anew; no false hold or new
        # cancellation-only capability was introduced.
        fresh = await speak(client, raw, "Review cart", view=view)
        assert fresh["kind"] == "preview" and snapshot(raw)["orders"] == before["orders"], fresh


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_group_view_cannot_leak_or_target_personal_or_other_actor_receipt(client, monkeypatch, mode):
    calls = mode_config(monkeypatch, mode)
    host, guest, view = actor(), actor(), uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        personal = await api_order(client, host, DISH)
        response = await client.post("/api/groups", headers=bearer(host), json={})
        assert response.status_code == 200
        group = response.json()
        cid = group["cart_id"]
        joined = await client.post("/api/groups/join", headers=bearer(guest), json={"invite": group["invite"]})
        assert joined.status_code == 200
        oid = await api_order(client, host, OTHER, cart=cid)
        # The closed group cart is a permitted owned order read, not a way to
        # access a personal or guest receipt from that context.
        await offer(client, host, view, "could you cancel my latest order please?", oid, calls, cart=cid)
        await no_offer(client, host, view, f"could you cancel order #{personal}?", calls, cart=cid)
        host_before = snapshot(host)
        await no_offer(client, guest, uuid4().hex, f"could you cancel order #{oid}?", calls, cart=cid)
        assert snapshot(host) == host_before
