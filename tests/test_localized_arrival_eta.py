"""Recognize a bounded delivery-time follow-up only with current owned receipt."""

from uuid import uuid4

import pytest

from genie import app as a
from genie.order_intents import parse_order_request
from tests.test_order_chat import block_external, fake_mode  # noqa: F401
from tests.test_order_eta_journey import actor, place, read, safe

PHRASES = (
    "kitni der mein aa jayega?",
    "kitni der me aajayega?",
    "kitna time mein aa jaayega?",
    "kitna samay mein pahunch jayega?",
    "कितनी देर में आ जाएगा?",
    "कितना समय में पहुंच जाएगा?",
)


@pytest.mark.parametrize("prompt", PHRASES)
def test_exact_localized_arrival_followup_requires_current_order_context(prompt):
    assert parse_order_request(prompt, context=False) is None
    parsed = parse_order_request(prompt, context=True)
    assert parsed.operation == "track" and parsed.target == "focus" and parsed.eta


@pytest.mark.parametrize("prompt", ("kitni der mein aa jayega if I order?", "mat batao kitni der mein aa jayega", "kitni der mein aa jayega and add Vada Pav"))
def test_not_a_complete_owned_arrival_read(prompt):
    parsed = parse_order_request(prompt, context=True)
    assert parsed is None or parsed.operation in {"clarify", "decline"}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("off", "verified", "full", "full_no_provider"))
async def test_actual_owned_order_localized_arrival_not_food_search(client, monkeypatch, mode):
    calls = fake_mode(monkeypatch, "off" if mode == "full_no_provider" else mode)
    if mode == "full_no_provider":
        monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
    raw, view = actor(), uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        oid = await place(client, raw, view)
        for prompt in PHRASES + ("kitni der lagegi?", "कितनी देर लगेगी?"):
            await read(client, raw, view, prompt, oid, calls, timing=True)
        await safe(client, raw, uuid4().hex, PHRASES[0])
        await safe(client, raw, view, "kitni der mein aa jayega if I order?", browse=True)
        await safe(client, raw, view, "mat batao kitni der mein aa jayega")
