"""Actual scoped API/MCP controls for verified quantity clarification."""
import json
import socket
from uuid import uuid4

import httpx
import pytest

from genie import app as a
from genie import chat_replay as replay
from genie import db as d
from tests.conftest import bearer
from tests.test_cart_reference_rollout import chat, raw_actor, read_only
from tests.test_visible_chat_scope import say, snapshot


@pytest.fixture
def provider_wire(monkeypatch):
    calls, attempts = [], []
    settings = {"operation": "set_total", "value": 2, "failure": None, "race": None}
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-quantity-only")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://quantity.models.example.test")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    for key in ("MODEL_DAILY_LIMIT", "MODEL_USER_DAILY_LIMIT", "MODEL_USER_MINUTE_LIMIT"):
        monkeypatch.setenv(key, "9999")
    def denied(*args, **kwargs):
        attempts.append("external")
        raise AssertionError("Unexpected outbound traffic")
    async def denied_async(*args, **kwargs):
        denied()
    monkeypatch.setattr(socket, "getaddrinfo", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", denied_async)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", denied)
    original = httpx.AsyncClient.post

    async def post(client, url, **kwargs):
        if not str(url).startswith(("https://", "http://")):
            return await original(client, url, **kwargs)
        assert str(url) == "https://quantity.models.example.test/chat/completions"
        body = kwargs["json"]
        name = body["tools"][0]["function"]["name"]
        text = body["messages"][-1]["content"]
        calls.append((name, text))
        if name == "interpret_turn":
            if settings["race"] is not None:
                racing = settings.pop("race")
                await racing()
            args = {"operation": settings["operation"], "subject": "", "value": settings["value"]}
        else:
            assert name == "interpret_meal"
            args = {"mode": "order", "query": "Pani Puri", "quantity": 9, "spend": 9000}
        encoded = json.dumps(args)
        if name == "interpret_turn" and settings["failure"] == "malformed":
            encoded = '{"operation":"set_total","subject":"","value":2,"value":9}'
        if name == "interpret_turn" and settings["failure"] == "unavailable":
            return httpx.Response(503, request=httpx.Request("POST", url))
        message = {
            "role": "assistant", "content": None,
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": encoded}}],
        }
        if name == "interpret_turn" and settings["failure"] == "duplicate":
            message["tool_calls"] *= 2
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "model": "deepseek-flash",
            "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
            "choices": [{"finish_reason": "tool_calls", "message": message}],
        })

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    yield calls, settings
    assert not attempts, attempts


def mode(monkeypatch, flag):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", flag)
    if flag == "off":
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)


async def seed(client, raw, uid, view):
    assert (await chat(client, raw, "add D2712", view))["kind"] == "preview"
    assert (await chat(client, raw, "add 3 D2713", view))["kind"] == "preview"
    assert snapshot(uid, view)["items"] == [("D2712", 1), ("D2713", 3)]


async def chat_or_stale(client, raw, text, view):
    """Admission must fail closed when the concurrent edit wins the lease."""
    response = await client.post("/api/chat", headers=bearer(raw), json={
        "text": text, "request_id": uuid4().hex, "view_id": view,
    })
    assert response.status_code == 200, response.text
    event = next(e for e in map(json.loads, response.text.splitlines()) if "done" in e or "error" in e)
    if "error" in event:
        assert event["code"] == "CHAT_STALE", event
        return {"kind": "blocked", "code": event["code"]}
    return event["done"]


def unchanged(before, after):
    assert (after["items"], after["cart_revision"], after["rules"]) == (
        before["items"], before["cart_revision"], before["rules"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize(("command", "op", "count", "expected"), [
    ("make it two", "set_total", 2, 2),
    ("one more", "increment", 1, 4),
])
async def test_verified_ambiguity_binds_literal_quantity_to_exact_owned_line(
    client, monkeypatch, provider_wire, flag, command, op, count, expected
):
    mode(monkeypatch, flag)
    calls, settings = provider_wire
    settings.update(operation=op, value=count)
    raw, uid = raw_actor()
    view, rid = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, uid, view)
        before = snapshot(uid, view)
        out = await chat(client, raw, command, view)
        assert out["kind"] == "clarify", out
        read_only(out)
        now = snapshot(uid, view)
        unchanged(before, now)
        pending = now["chat"].get("pending")
        assert pending["kind"] == "quantity_line"
        assert pending["actor"] == uid and pending["cart"] == uid
        assert pending["revision"] == before["cart_revision"]
        assert pending["operation"] == op and pending["quantity"] == count
        assert {x["dish_id"] for x in pending["lines"]} == {"D2712", "D2713"}
        before_calls = len(calls)
        status, reply = await say(client, raw, "D2713", view, rid=rid)
        assert status == 200 and reply["kind"] == "preview", reply
        assert snapshot(uid, view)["items"] == [("D2712", 1), ("D2713", expected)]
        assert len(calls) == before_calls
        assert (await say(client, raw, "D2713", view, rid=rid)) == (status, reply)
        assert snapshot(uid, view)["items"] == [("D2712", 1), ("D2713", expected)]
        final = snapshot(uid, view)
        another = await chat(client, raw, "D2713", view)
        assert another["kind"] == "clarify"
        read_only(another)
        unchanged(final, snapshot(uid, view))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["verified", "full"])
@pytest.mark.parametrize(("operation", "value", "failure"), [
    ("increment", 2, None), ("set_total", 9, None),
    ("set_total", 2, "malformed"), ("set_total", 2, "duplicate"),
    ("set_total", 2, "unavailable"),
])
async def test_unverified_or_malformed_provider_never_creates_followup_authority(
    client, monkeypatch, provider_wire, flag, operation, value, failure
):
    mode(monkeypatch, flag)
    _, settings = provider_wire
    settings.update(operation=operation, value=value, failure=failure)
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, uid, view)
        before = snapshot(uid, view)
        reply = await chat(client, raw, "make it two", view)
        assert reply["kind"] == "clarify"
        read_only(reply)
        now = snapshot(uid, view)
        unchanged(before, now)
        assert now["chat"].get("pending") is None
        assert now["chat"].get("require_explicit_dish") is True
        bare = await chat(client, raw, "D2713", view)
        assert bare["kind"] == "clarify"
        read_only(bare)
        unchanged(before, snapshot(uid, view))
        reply = await chat(client, raw, "make D2713 two", view)
        assert reply["kind"] == "preview", reply
        assert snapshot(uid, view)["items"] == [("D2712", 1), ("D2713", 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_current_line_question_cannot_leak_across_view_or_reset(
    client, monkeypatch, provider_wire, flag
):
    mode(monkeypatch, flag)
    raw, uid = raw_actor()
    view, foreign_view = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, uid, view)
        assert (await chat(client, raw, "make it two", view))["kind"] == "clarify"
        before = snapshot(uid, view)
        assert before["chat"]["pending"]["kind"] == "quantity_line"
        out = await chat(client, raw, "D2713", foreign_view)
        assert out["kind"] == "clarify"
        read_only(out)
        unchanged(before, snapshot(uid, view))
        assert snapshot(uid, view)["chat"]["pending"]["kind"] == "quantity_line"
        reset = await client.post("/api/chat/reset", headers=bearer(raw), json={"view_id": view})
        assert reset.status_code == 200
        after_reset = await chat(client, raw, "D2713", view)
        assert after_reset["kind"] == "clarify"
        read_only(after_reset)
        unchanged(before, snapshot(uid, view))
        add = await chat(client, raw, "add D2713", view)
        assert add["kind"] == "preview", add
        assert snapshot(uid, view)["items"] == [("D2712", 1), ("D2713", 4)]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["verified", "full"])
@pytest.mark.parametrize("invalidate", ["changed", "expired"])
async def test_stale_or_expired_line_question_never_reinterprets_bare_code(
    client, monkeypatch, provider_wire, flag, invalidate
):
    mode(monkeypatch, flag)
    raw, uid = raw_actor()
    view, other = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, uid, view)
        assert (await chat(client, raw, "make it two", view))["kind"] == "clarify"
        if invalidate == "changed":
            assert (await chat(client, raw, "make D2712 two", other))["kind"] == "preview"
        else:
            with d.transaction() as db:
                row = db.get(d.Chat, replay.scope_key(uid, uid, view))
                memory = dict(row.state)
                memory["pending"] = {**memory["pending"], "expires_at": d.now()-1}
                row.state = memory
        before = snapshot(uid, view)
        out = await chat(client, raw, "D2713", view)
        assert out["kind"] == "clarify"
        read_only(out)
        unchanged(before, snapshot(uid, view))
        again = await chat(client, raw, "D2713", view)
        assert again["kind"] == "clarify"
        unchanged(before, snapshot(uid, view))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["verified", "full"])
async def test_race_during_provider_does_not_admit_stale_line_question(
    client, monkeypatch, provider_wire, flag
):
    mode(monkeypatch, flag)
    _, settings = provider_wire
    raw, uid = raw_actor()
    view, other = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, uid, view)

        async def race():
            assert (await chat(client, raw, "make D2712 two", other))["kind"] == "preview"

        settings["race"] = race
        out = await chat_or_stale(client, raw, "make it two", view)
        assert out["kind"] in ("clarify", "blocked")
        before = snapshot(uid, view)
        assert before["items"] == [("D2712", 2), ("D2713", 3)]
        assert before["chat"].get("pending") is None
        assert (await chat(client, raw, "D2713", view))["kind"] == "clarify"
        unchanged(before, snapshot(uid, view))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["verified", "full"])
async def test_visible_new_cards_block_old_line_targetless_followup(
    client, monkeypatch, provider_wire, flag
):
    mode(monkeypatch, flag)
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await seed(client, raw, uid, view)
        cards = await chat(client, raw, "show vada pav from Urban Junction 109", view)
        assert cards["kind"] == "options"
        before = snapshot(uid, view)
        out = await chat(client, raw, "make it two", view)
        assert out["kind"] == "clarify"
        read_only(out)
        now = snapshot(uid, view)
        unchanged(before, now)
        assert now["chat"].get("pending") is None
        bare = await chat(client, raw, "D2713", view)
        assert bare["kind"] == "clarify"
        unchanged(before, snapshot(uid, view))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_fresh_bare_new_code_keeps_legacy_control_but_explicit_add_required_for_line(
    client, monkeypatch, provider_wire, flag
):
    mode(monkeypatch, flag)
    raw, uid = raw_actor()
    first, second = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        assert (await chat(client, raw, "D2713", first))["kind"] == "preview"
        before = snapshot(uid, first)
        assert before["items"] == [("D2713", 1)]
        assert (await chat(client, raw, "D2713", second))["kind"] == "clarify"
        unchanged(before, snapshot(uid, first))
        assert (await chat(client, raw, "add D2713", second))["kind"] == "preview"
        assert snapshot(uid, first)["items"] == [("D2713", 2)]


@pytest.mark.asyncio
async def test_racing_new_bare_choice_cannot_increment_newly_added_line(
    client, monkeypatch, provider_wire,
):
    from genie import agent

    mode(monkeypatch, "off")
    raw, uid = raw_actor()
    view, other = uuid4().hex, uuid4().hex
    original = agent.Turn.tool
    raced = False

    async def tool(self, name, **kwargs):
        nonlocal raced
        result = await original(self, name, **kwargs)
        if self.text == "D2713" and name == "view_cart" and not raced:
            raced = True
            assert (await chat(client, raw, "add D2713", other))["kind"] == "preview"
        return result

    monkeypatch.setattr(agent.Turn, "tool", tool)
    async with a.app.router.lifespan_context(a.app):
        out = await chat_or_stale(client, raw, "D2713", view)
        assert raced
        assert out["kind"] in ("clarify", "blocked"), out
        assert snapshot(uid, view)["items"] == [("D2713", 1)]
