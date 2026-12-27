"""Actual post-order receipt reads, not menu ETA filters or checkout actions."""

from uuid import uuid4

import pytest

from genie import app as a
from genie import db as d
from tests.test_api_mcp import web_user
from tests.test_order_chat import (
    api_order,
    block_external,  # noqa: F401
    fake_mode,
    order_status,
    snapshot,
    speak,
)

DISH = "D0515"  # Vada Pav (Large), Dosa Cafe 21, Delhi, ₹138
MODES = ["off", "verified", "full"]


def actor():
    return web_user(city="Delhi", diet="veg", budget=1500, address="12 Test Road Delhi 110001")[0]


def phase(oid, state):
    age = {"PREPARING": 60_000, "DELIVERED": 160_000, "CANCELLED": 20_000}[state]
    with d.transaction() as db:
        row = db.get(d.Order, oid)
        row.speed = 0.001
        row.created = d.now() - age
        row.cancelled = d.now() - 1_000 if state == "CANCELLED" else None
    assert order_status(oid) == state


async def place(client, raw, view):
    quote = await speak(client, raw, f"add {DISH}", view=view)
    assert quote["kind"] == "preview", quote
    placed = await speak(client, raw, "yes", view=view)
    assert placed["kind"] == "order", placed
    receipt = placed["order"]
    assert receipt["total"] == 138 and receipt["restaurant"] == "Dosa Cafe 21"
    phase(receipt["order_id"], "PREPARING")
    return receipt["order_id"]


async def read(client, raw, view, prompt, oid, calls, timing=False):
    before = snapshot(raw)
    count = len(calls)
    out = await speak(client, raw, prompt, view=view)
    assert out["kind"] == "order", (prompt, out)
    assert [x["name"] for x in out["trace"]] == ["track_order"], out
    assert not out.get("options") and snapshot(raw) == before, out
    assert len(calls) == count, out
    receipt = out["order"]
    assert receipt["order_id"] == oid and receipt["status"] == order_status(oid), out
    if timing and receipt["status"] not in {"DELIVERED", "CANCELLED"}:
        original = before["orders"][oid]["snapshot"]["eta_minutes"]
        assert receipt["eta_minutes"] == original
        assert str(original) in out["text"]
        assert ("estimate" in out["text"].lower() or "अनुमान" in out["text"]), out
        assert ("live remaining" in out["text"].lower() or "लाइव अनुमान" in out["text"]), out
    if receipt["status"] in {"DELIVERED", "CANCELLED"}:
        assert "estimate" not in out["text"].lower() and "अनुमान" not in out["text"], out
    return out


async def safe(client, raw, view, prompt, *, browse=False):
    before = snapshot(raw)
    out = await speak(client, raw, prompt, view=view)
    assert snapshot(raw) == before, (prompt, out)
    assert not out.get("order"), (prompt, out)
    forbidden = {"track_order", "cancel_order", "place_order", "add_to_cart", "preview_order"}
    assert not forbidden.intersection(x["name"] for x in out["trace"]), (prompt, out)
    if not browse:
        assert out["kind"] in {"clarify", "blocked", "declined"}, (prompt, out)
        assert not out.get("options"), (prompt, out)
    return out


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_reported_eta_and_adjacent_multilingual_journey(client, monkeypatch, mode):
    calls = fake_mode(monkeypatch, mode)
    raw, view = actor(), uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        oid = await place(client, raw, view)
        # No reset, new view, synthetic re-anchor, or provider interpretation
        # between the user's real multi-turn variants.
        for prompt, timing in [
            ("what's the order status?", False),
            ("how long would it take", True),
            ("I am asking about the order order I did how much time my order to take to deliver", True),
            ("Vada Pav from dosa Cafe 21 that I ordered just right now how much time does it take", True),
            ("when will it get here?", True),
            ("how much longer?", True),
            ("is it on the way?", False),
            ("how many minutes until my order arrives?", True),
            ("ETA?", True),
            ("where is it?", False),
            ("kitni der lagegi?", True),
            ("abhi tak kahan pahucha?", False),
            ("please ETA batao", True),
            ("kitna waqt lagega?", True),
            ("मेरे ऑर्डर की डिलीवरी में कितना समय लगेगा?", True),
            ("कितनी देर लगेगी?", True),
            ("यह कहाँ है?", False),
        ]:
            await read(client, raw, view, prompt, oid, calls, timing)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_receipt_name_filters_and_owned_current_scope(client, monkeypatch, mode):
    calls = fake_mode(monkeypatch, mode)
    raw, view = actor(), uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        oid = await place(client, raw, view)
        for prompt in [
            "I ordered Vada Pav from Dosa Cafe 21; how much time?",
            "how long for the Vada Pav from Dosa Cafe 21 that I ordered?",
            "how long until my order of Vada Pav arrives?",
            f"how much time for my Vada Pav order #{oid} from Dosa Cafe 21?",
            "मेरे वड़ा पाव का ऑर्डर कब आएगा?",
        ]:
            await read(client, raw, view, prompt, oid, calls, True)
        for prompt in [
            "I ordered Gulab Jamun from Dosa Cafe 21; how much time?",
            "how much time for the Gulab Jamun from Dosa Cafe 21 that I ordered?",
            "how long for my Gulab Jamun order from Dosa Cafe 21?",
            f"how much time for order #{oid} from Imaginary Cafe?",
            f"how long for my Gulab Jamun order #{oid} from Dosa Cafe 21?",
        ]:
            await safe(client, raw, view, prompt)
        newer = await api_order(client, raw, "D0505", age=60_000)
        for prompt in ("my order ETA please", "how long for my Vada Pav order from Dosa Cafe 21?"):
            await safe(client, raw, view, prompt)
        await read(client, raw, view, f"track order #{oid}", oid, calls)
        await read(client, raw, view, "how long would it take?", oid, calls, True)
        await read(client, raw, view, "how long until my latest order arrives?", newer, calls, True)
        await read(client, raw, view, "track my last order", newer, calls)
        await read(client, raw, view, "where is my latest order?", newer, calls)
        outsider = actor()
        await safe(client, outsider, uuid4().hex, f"how much time for order #{oid}?")
        await safe(client, raw, uuid4().hex, "how long would it take?")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_terminal_receipt_status_and_prospective_time(client, monkeypatch, mode):
    calls = fake_mode(monkeypatch, mode)
    raw, view = actor(), uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        # Pre-order ETA language stays in the menu lane, not tracking.
        result = await safe(client, raw, view, "show Vada Pav from Dosa Cafe 21 under 40 minutes", browse=True)
        assert result["kind"] == "options", result
        oid = await place(client, raw, view)
        for prompt in [
            "If I order Vada Pav, how long will it take?",
            "how much time to order from Dosa Cafe 21?",
            "show Vada Pav from Dosa Cafe 21 under 40 minutes",
        ]:
            await safe(client, raw, view, prompt, browse=True)
        for state in ("DELIVERED", "CANCELLED"):
            phase(oid, state)
            await read(client, raw, view, f"track order #{oid}", oid, calls)
            await read(client, raw, view, "how long would it take?", oid, calls, True)
        for prompt in ("is it cancelled now?", "ab cancel ho gaya kya?", "ऑर्डर रद्द हुआ क्या?"):
            await read(client, raw, view, prompt, oid, calls)
        for prompt in ("do not tell me my order ETA", "if I say cancel my order would it take less time?", "where is my order and add Vada Pav"):
            await safe(client, raw, view, prompt)
