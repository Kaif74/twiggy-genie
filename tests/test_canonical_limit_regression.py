"""Literal canonical limits are independent of model availability and never relax scope."""
import json
import socket
import uuid

import pytest

from genie import app as a
from genie import conversation_runtime as runtime
from genie import db as d
from tests.conftest import bearer
from tests.test_api_mcp import web_user
from tests.test_food_declarations import add, basket, chat, no_orders, quote


@pytest.fixture(autouse=True)
def network_denied(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("external network attempted")
    monkeypatch.setattr(socket, "getaddrinfo", denied)
    monkeypatch.setattr(socket, "create_connection", denied)


@pytest.mark.parametrize("mode", ["off", "verified", "full"])
@pytest.mark.parametrize("provider_state", ["missing", "fault"])
@pytest.mark.parametrize(("text", "expected"), [
    ("set limit 1000", 1000), ("set limit 0", 0), ("set limit to ₹1,000", 1000),
    ("set limit 500!", 500), ("set limit 500.", 500),
])
@pytest.mark.asyncio
async def test_literal_limit_uses_authoritative_path_without_provider(
    client, monkeypatch, mode, provider_state, text, expected
):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    calls = []
    if provider_state == "fault":
        monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-test")
        monkeypatch.setenv("DEEPSEEK_MODEL", "synthetic-model")

    async def unavailable(*args, **kwargs):
        calls.append(True)
        raise AssertionError("canonical limit must never invoke the provider")

    monkeypatch.setattr(runtime, "request_tool", unavailable)
    raw, _ = web_user(budget=1500)
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        request_id = uuid.uuid4().hex
        payload = {"request_id": request_id, "text": text}
        response = await client.post("/api/chat", headers=bearer(raw), json=payload)
        assert response.status_code == 200
        answer = json.loads(response.text.splitlines()[-1])["done"]
        assert answer["kind"] == "cart", answer
        after = await basket(client, raw)
        assert after["order_limit"] == expected and after["owner_saved_budget"] == 1500
        assert after["items"] == [] and after["revision"] == before["revision"] + 1
        # Identical request replay cannot apply the cap a second time.
        duplicate = await client.post("/api/chat", headers=bearer(raw), json=payload)
        assert duplicate.status_code == 200
        assert await basket(client, raw) == after
        assert not calls
        await no_orders(client, raw)


@pytest.mark.parametrize("mode", ["verified", "full"])
@pytest.mark.parametrize("prediction", ["unavailable", "wrong_amount"])
@pytest.mark.asyncio
async def test_noncanonical_budget_candidate_fails_closed_without_valid_proposal(
    client, monkeypatch, mode, prediction
):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-test")
    monkeypatch.setenv("DEEPSEEK_MODEL", "synthetic-model")
    calls = []

    async def provider(body, usage, user_id, config, decode):
        calls.append(body["messages"][-1]["content"])
        if prediction == "wrong_amount":
            return runtime.Interpretation(operation="budget_change", subject="", value=900)
        return None

    monkeypatch.setattr(runtime, "request_tool", provider)
    raw, _ = web_user(budget=1500)
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        answer = await chat(client, raw, "set order limit to 500")
        assert answer["kind"] == "clarify"
        assert calls == ["set order limit to 500"]
        assert await basket(client, raw) == before
        await no_orders(client, raw)


@pytest.mark.parametrize("mode", ["off", "verified", "full"])
@pytest.mark.asyncio
async def test_canonical_limit_preserves_group_host_authority_and_stales_preview(
    client, monkeypatch, mode
):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    owner, _ = web_user(budget=1500)
    guest, _ = web_user(budget=1500)
    async with a.app.router.lifespan_context(a.app):
        new = (await client.post("/api/groups", headers=bearer(owner), json={})).json()
        gid = new["cart_id"]
        joined = await client.post("/api/groups/join", headers=bearer(guest), json={"invite": new["invite"]})
        assert joined.status_code == 200
        assert (await add(client, owner, "D0001", cart_id=gid)).status_code == 200
        old = await quote(client, owner, gid)
        assert old.status_code == 200
        before = await basket(client, owner, gid)
        denied = await chat(client, guest, "set limit 1000", gid)
        assert denied["kind"] == "blocked"
        assert await basket(client, owner, gid) == before
        changed = await chat(client, owner, "set limit 200", gid)
        assert changed["kind"] == "cart"
        after = await basket(client, owner, gid)
        assert after["order_limit"] == 200 and after["owner_saved_budget"] == 1500
        assert after["items"] == before["items"] and "BUDGET" in after["blockers"]
        with d.transaction(False) as db:
            assert db.get(d.Preview, d.digest(old.json()["confirmation_id"])).stage == "stale"
        assert (await quote(client, owner, gid)).status_code == 409
        assert (await basket(client, owner))["order_limit"] is None
        assert (await basket(client, guest))["order_limit"] is None
        await no_orders(client, owner)
        await no_orders(client, guest)


@pytest.mark.parametrize("mode", ["off", "verified", "full"])
@pytest.mark.parametrize("text", [
    "set limit 500?", "set limit 500?!", "set limit 500?！",
    "set limit 500？", "？set limit 500", "?set limit 500",
    "set limit 500 if I order", "If I set limit 500",
])
@pytest.mark.asyncio
async def test_question_and_conditional_never_authorize_limit(
    client, monkeypatch, mode, text
):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-test")
    monkeypatch.setenv("DEEPSEEK_MODEL", "synthetic-model")
    async def no_proposal(*args, **kwargs):
        return None
    monkeypatch.setattr(runtime, "request_tool", no_proposal)
    # The fallback model cannot supply authority; only literal or verified
    # commands may mutate this cart.
    from genie import intent
    async def neutral(*args, **kwargs):
        return intent.Intent()
    monkeypatch.setattr(intent, "request_tool", neutral)
    raw, _ = web_user(budget=1500)
    async with a.app.router.lifespan_context(a.app):
        before = await basket(client, raw)
        answer = await chat(client, raw, text)
        assert answer["kind"] == "clarify"
        assert await basket(client, raw) == before
        await no_orders(client, raw)


@pytest.mark.parametrize("text", [
    "set limit -500", "set limit $500", "set limit 500 and add dosa",
    "raise limit 500", "set limit 500?", "set limit 500?!",
    "set limit 500?！", "?set limit 500", "？set limit 500", "change my budget to 500",
    "set saved profile budget to 500", "set order limit to 500",
])
def test_noncanonical_scope_or_amount_is_never_literal_bypass(text, monkeypatch):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "verified")
    # A fully supported noncanonical typed command stays eligible. Malformed
    # and unrelated commands do not gain a bypass from this fix.
    from genie.turn_context import is_canonical_order_limit
    assert not is_canonical_order_limit(text)
