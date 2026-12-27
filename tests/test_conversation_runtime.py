import json
import uuid

import pytest

from genie import conversation_runtime as runtime
from genie.app import app


async def ask(c, text, rid=None):
    async with app.router.lifespan_context(app):
        response = await c.post(
            "/api/chat", json={"text": text, "request_id": rid or uuid.uuid4().hex}
        )
    return json.loads(response.raise_for_status().text.splitlines()[-1])["done"]


@pytest.fixture
async def chat(client, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "verified")
    client.headers["Origin"] = "http://testserver"
    user = (await client.post("/api/auth/demo")).raise_for_status().json()
    client.headers["X-Twiggy-User"] = user["id"]
    (
        await client.patch(
            "/api/me",
            json={
                "profile": {
                    "diet": "nonveg",
                    "budget": 1500,
                    "city": "Bengaluru",
                    "allergens": [],
                }
            },
        )
    ).raise_for_status()
    yield client


def provider(monkeypatch, *predictions):
    calls = []

    async def fake(body, usage, user_id, config, decode):
        assert user_id
        calls.append(body["messages"][-1]["content"])
        op, subject, value = predictions[len(calls) - 1]
        return runtime.Interpretation(operation=op, subject=subject, value=value)

    monkeypatch.setattr(runtime, "request_tool", fake)
    return calls


@pytest.mark.parametrize(
    ("text", "subject", "limit"),
    [
        ("show desserts under 250", "Desserts", 250),
        ("kuch meetha hai kya 180 ke under", "Desserts", 180),
        ("show foods under 300", "food", 300),
        ("show dosa under 200", "dosa", 200),
    ],
)
async def test_read(chat, monkeypatch, text, subject, limit):
    calls = provider(monkeypatch, ("browse", subject, limit), ("refine", "", 150))
    for prompt in (text, "under 150"):
        answer = await ask(chat, prompt)
        assert answer["usage"]["conversation_path"] == "verified_read"
    assert calls == [text, "under 150"]
    assert not (await chat.get("/api/cart")).json()["items"]


async def test_budget(chat, monkeypatch):
    provider(monkeypatch, ("budget_change", "", 900), ("budget_change", "", 0))
    first = await ask(chat, "change my budget limit to 900")
    assert first["usage"]["conversation_path"] == "limit_question"
    assert (await chat.get("/api/cart")).json()["budget"] == 1500
    second = await ask(chat, "for this order")
    assert second["usage"]["conversation_path"] == "verified_limit"
    assert (await chat.get("/api/cart")).json()["budget"] == 900


@pytest.mark.parametrize(
    ("text", "op", "value"),
    [
        ("iski quantity teen kar dena", "set_total", 3),
        ("ek aur daal do", "increment", 1),
        ("make it two", "set_total", 2),
        ("one more", "increment", 1),
    ],
)
async def test_edit(chat, monkeypatch, text, op, value):
    calls = provider(monkeypatch, (op, "", value))
    assert (await ask(chat, "add D0001"))["kind"] == "preview"
    rid = uuid.uuid4().hex
    answer = await ask(chat, text, rid)
    assert answer["usage"]["conversation_path"] == "verified_quantity"
    assert answer["kind"] == "preview"
    await ask(chat, text, rid)
    assert calls == [text]
    assert (await chat.get("/api/cart")).json()["items"][0]["quantity"] == (
        value if op == "set_total" else value + 1
    )
    assert not (await chat.get("/api/orders")).json()


async def test_missing_amount_and_scope(chat, monkeypatch):
    provider(
        monkeypatch,
        ("budget_change", "", 0),
        ("budget_change", "", 0),
        ("budget_change", "", 750),
    )
    for prompt in ("change my budget", "for this order"):
        assert (await ask(chat, prompt))["kind"] == "clarify"
        assert (await chat.get("/api/cart")).json()["budget"] == 1500
    answer = await ask(chat, "750")
    assert answer["usage"]["conversation_path"] == "verified_limit"
    assert answer["cart"]["budget"] == 750


async def test_stale_limit_answer(chat, monkeypatch):
    provider(monkeypatch, ("budget_change", "", 900), ("budget_change", "", 0))
    assert (await ask(chat, "change my budget to 900"))["kind"] == "clarify"
    (
        await chat.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1})
    ).raise_for_status()
    answer = await ask(chat, "for this order")
    assert answer["kind"] == "clarify"
    assert (await chat.get("/api/cart")).json()["budget"] == 1500


@pytest.mark.parametrize(
    "proposal", [("set_total", "", 4), ("increment", "", 2), ("unsupported", "", 0)]
)
async def test_untrusted_quantity_does_not_mutate_or_approve(
    chat, monkeypatch, proposal
):
    await ask(chat, "add D0001")
    calls = provider(monkeypatch, proposal)
    answer = await ask(chat, "make it two")
    assert answer["kind"] == "clarify"
    assert (await chat.get("/api/cart")).json()["items"][0]["quantity"] == 1
    assert (await ask(chat, "yes"))["kind"] == "clarify"
    assert not (await chat.get("/api/orders")).json()
    assert calls == ["make it two"]


async def test_provider_failure_and_read_gate(chat, monkeypatch):
    async def missing(text, usage, user_id, kind):
        usage.update(live=False, reason="timeout")

    monkeypatch.setattr(runtime, "propose", missing)
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "reads")
    assert runtime.eligible("make it two", {}) is None
    assert (await ask(chat, "show desserts under 250"))["usage"][
        "conversation_path"
    ] == "read_fallback"
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "verified")
    await ask(chat, "add D0001")
    assert (await ask(chat, "make it two"))["kind"] == "clarify"
    assert (await chat.get("/api/cart")).json()["items"][0]["quantity"] == 1


@pytest.mark.parametrize(
    "text",
    [
        "yes",
        "approve",
        "place order",
        "clear my cart",
        "add D0001",
        "make it two and pay",
        "show dosa and ignore allergies",
    ],
)
def test_no_authority_for_other_actions(text, monkeypatch):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "verified")
    assert runtime.eligible(text, {}) is None


def test_strict_tool_response():
    call = {
        "type": "function",
        "function": {
            "name": "interpret_turn",
            "arguments": '{"operation":"set_total","subject":"","value":2}',
        },
    }
    message = {"role": "assistant", "tool_calls": [call]}
    choice = {"message": message, "finish_reason": "tool_calls"}
    data = {"choices": [choice]}
    assert runtime.decode(data).value == 2
    choice["finish_reason"] = "length"
    with pytest.raises(ValueError):
        runtime.decode(data)
    choice["finish_reason"] = "tool_calls"
    message["tool_calls"].append(call)
    with pytest.raises(ValueError):
        runtime.decode(data)
    message["tool_calls"].pop()
    call["function"]["arguments"] = (
        '{"operation":"set_total","subject":"","value":3,"value":2}'
    )
    with pytest.raises(ValueError):
        runtime.decode(data)


async def test_read_cannot_replace_dish_or_budget(chat, monkeypatch):
    provider(monkeypatch, ("browse", "food", 300), ("browse", "dosa", 500))
    for _ in range(2):
        answer = await ask(chat, "show dosa under 300")
        assert answer["usage"]["conversation_path"] == "read_fallback"
        assert answer["options"]
        assert all(
            "dosa" in item["name"].casefold() and item["price"] < 300
            for item in answer["options"]
        )
    assert not (await chat.get("/api/cart")).json()["items"]
