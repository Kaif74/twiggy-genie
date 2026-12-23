"""Offline conversation tests: actual app/MCP with fake model completions."""

import asyncio
import json

import httpx
import pytest

from genie import agent, replies
from genie import app as app_mod
from genie import db as d
from tests.conftest import BASE_URL, bearer
from tests.test_agent import new_eval, order_count, turn
from tests.test_api_mcp import web_user


@pytest.fixture
def fake_provider(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-provider-key")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://models.example.test")
    for scope in (
        "MODEL_DAILY_LIMIT",
        "MODEL_USER_DAILY_LIMIT",
        "MODEL_USER_MINUTE_LIMIT",
    ):
        monkeypatch.setenv(scope, "100")
    calls = []
    intent = {"cuisine": "Desserts", "mode": "search", "language": "en"}
    settings = {"plan": {"opener": "dessert", "question": "choose"}}
    original = httpx.AsyncClient.post

    async def post(client, url, **kwargs):
        if not str(url).startswith("https://"):
            return await original(client, url, **kwargs)
        assert url == "https://models.example.test/chat/completions"
        assert kwargs["headers"]["Authorization"] == "Bearer synthetic-provider-key"
        body = kwargs["json"]
        name = body["tools"][0]["function"]["name"]
        calls.append((name, body))
        assert name in ("interpret_meal", "choose_reply")
        if name == "interpret_meal" and settings.get("intent_failure"):
            return httpx.Response(503, request=httpx.Request("POST", url))
        if name == "choose_reply":
            if settings.get("reply_failure") == "provider":
                return httpx.Response(503, request=httpx.Request("POST", url))
            if settings.get("reply_failure") == "timeout":
                raise httpx.ReadTimeout("fake")
            if settings.get("reply_failure") == "deadline":
                await asyncio.sleep(10)
        args = intent if name == "interpret_meal" else settings["plan"]
        message = {
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ]
        }
        if name == "choose_reply" and "message" in settings:
            message = settings["message"]
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "model": "deepseek-flash",
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 10,
                    "total_tokens": 50,
                }
                if name == "interpret_meal"
                else {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
                "choices": [{"message": message}],
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    return calls, intent, settings


def assert_empty(uid):
    assert order_count(uid) == 0
    with d.transaction(False) as db:
        assert not list(db.scalars(d.select(d.Line).where(d.Line.cart == uid)))


def quota_used(scope):
    with d.transaction(False) as db:
        row = db.get(d.ModelQuota, scope)
        return row.used if row else 0


@pytest.mark.asyncio
async def test_default_reproduces_fixed_template_after_successful_model(
    fake_provider, monkeypatch
):
    monkeypatch.delenv("GENIE_CONTEXTUAL_REPLIES", raising=False)
    calls, intent, _ = fake_provider
    raw, uid = new_eval(diet="veg", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        english = await turn(raw, uid, "show desserts under 300", live=True)
        assert english["kind"] == "options"
        assert english["text"] == "Here’s what I found. Which would you like?"
        assert english["usage"]["live"] is True
        assert english["usage"]["served_model"] == "deepseek-flash"
        assert english["usage"]["total_tokens"] == 50
        assert "reply" not in english["usage"]
        intent["language"] = "hi"
        hinglish = await turn(raw, uid, "kuch meetha hai kya", live=True)
        assert hinglish["kind"] == "options"
        assert hinglish["text"] == "Yeh options kaise hain?"
        assert "reply" not in hinglish["usage"]
    assert [name for name, _ in calls] == ["interpret_meal", "interpret_meal"]
    assert_empty(uid)


async def chat(client, token, text, request_id):
    response = await client.post(
        "/api/chat",
        headers=bearer(token),
        json={"text": text, "request_id": request_id},
    )
    assert response.status_code == 200, response.text
    lines = [json.loads(line) for line in response.text.splitlines()]
    assert not [row for row in lines if "error" in row], lines
    answer = next(row["done"] for row in lines if "done" in row)
    assert (
        "".join(row["delta"] for row in lines if "delta" in row).strip()
        == answer["text"]
    )
    return answer


@pytest.mark.asyncio
async def test_contextual_ndjson_reply_grounded_varied_and_replay_safe(
    fake_provider, monkeypatch, client
):
    calls, intent, settings = fake_provider
    token, mailbox = web_user(
        diet="veg", budget=500, address="Synthetic private lane 901"
    )
    first_text = "show desserts under 300"
    async with app_mod.app.router.lifespan_context(app_mod.app):
        baseline = await chat(client, token, first_text, "baseline-0001")
        monkeypatch.setenv("GENIE_CONTEXTUAL_REPLIES", "1")
        first = await chat(client, token, first_text, "contextual-0001")
        assert first["kind"] == "options"
        assert first["options"] == baseline["options"]
        assert (
            first["text"]
            == "Here are the dessert suggestions I found. What looks good to you?"
        )
        assert first["usage"]["live"] is True and first["usage"]["total_tokens"] == 50
        assert first["usage"]["reply"] == {
            "mode": "contextual",
            "attempted": True,
            "served_model": "deepseek-flash",
            "prompt_tokens": 12,
            "completion_tokens": 3,
            "total_tokens": 15,
        }
        assert await chat(client, token, first_text, "contextual-0001") == first
        intent["language"] = "hi"
        settings["plan"] = {"opener": "warm", "question": "refine"}
        second = await chat(client, token, "kuch meetha hai kya", "contextual-0002")
        assert (
            second["text"]
            == "In suggestions par ek nazar daaliye. Kuch pasand aaya ya aur options dekhein?"
        )
        assert second["kind"] == "options"
        settings["plan"] = {"opener": "dessert", "question": "try"}
        hindi = await chat(client, token, "कुछ मीठा है क्या?", "contextual-0003")
        assert hindi["text"] == "ये रहे मिठाई के सुझाव। इनमें से कुछ आज़माना चाहेंगे?"
        cart = (await client.get("/api/cart", headers=bearer(token))).json()
        assert cart["items"] == []
    assert quota_used("global") == 7  # baseline + three pairs; replay costs nothing
    prompts = [body for name, body in calls if name == "choose_reply"]
    assert len(prompts) == 3
    assert all("Synthetic private lane" not in json.dumps(body) for body in prompts)
    assert all(mailbox not in json.dumps(body) for body in prompts)
    assert all("synthetic-provider-key" not in json.dumps(body) for body in prompts)
    assert all(token not in json.dumps(body) for body in prompts)
    assert all(first_text not in json.dumps(body) for body in prompts)
    assert all("kuch meetha hai kya" not in json.dumps(body) for body in prompts)
    contexts = [json.loads(body["messages"][1]["content"]) for body in prompts]
    assert contexts[0]["previous"] is None
    assert contexts[0]["current"]["theme"] == "dessert"
    assert contexts[1]["previous"]["opener"] == "dessert"
    assert contexts[2]["previous"]["language"] == "hinglish"
    assert contexts[2]["current"]["language"] == "hi"


@pytest.mark.asyncio
async def test_contextual_no_match_is_still_no_match(fake_provider, monkeypatch):
    _, _, settings = fake_provider
    settings["plan"] = {"opener": "warm", "question": "refine"}
    monkeypatch.setenv("GENIE_CONTEXTUAL_REPLIES", "1")
    raw, uid = new_eval(diet="veg", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await turn(raw, uid, "show desserts under 1", live=True)
    assert answer["kind"] == "no_match" and "options" not in answer
    assert (
        answer["text"]
        == "Nothing quite matched the current filters this time. Would you like to look for a different dish?"
    )
    assert answer["usage"]["reply"]["mode"] == "contextual"
    assert_empty(uid)


@pytest.mark.parametrize("failure", ["provider", "timeout", "deadline"])
@pytest.mark.asyncio
async def test_provider_failure_keeps_original_and_attempt_count(
    fake_provider, monkeypatch, failure
):
    _, _, settings = fake_provider
    settings["reply_failure"] = failure
    monkeypatch.setenv("GENIE_CONTEXTUAL_REPLIES", "1")
    if failure == "deadline":
        monkeypatch.setattr(replies, "REPLY_TIMEOUT", 0.01)
    raw, uid = new_eval(diet="veg", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await turn(raw, uid, "show desserts under 300", live=True)
    assert answer["kind"] == "options"
    assert answer["text"] == "Here’s what I found. Which would you like?"
    assert answer["usage"]["live"] is True and answer["usage"]["total_tokens"] == 50
    assert answer["usage"]["reply"] == {
        "mode": "fallback",
        "attempted": True,
        "reason": "timeout" if failure == "deadline" else failure,
    }
    assert quota_used("global") == 2
    assert_empty(uid)


@pytest.mark.parametrize(
    "plan",
    [
        {"opener": "Your order was placed.", "question": "choose"},
        {"opener": "direct", "question": "choose", "free_text": "Allergen safe."},
        {"opener": ["direct"], "question": "choose"},
        {"opener": "direct"},
    ],
)
@pytest.mark.asyncio
async def test_reject_untrusted_or_malformed_plans(fake_provider, monkeypatch, plan):
    _, _, settings = fake_provider
    settings["plan"] = plan
    monkeypatch.setenv("GENIE_CONTEXTUAL_REPLIES", "1")
    raw, uid = new_eval(diet="veg", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await turn(raw, uid, "show desserts under 300", live=True)
    assert answer["text"] == "Here’s what I found. Which would you like?"
    assert answer["usage"]["reply"]["reason"] == "invalid_plan"
    assert answer["usage"]["reply"]["attempted"] is True
    assert "Your order" not in answer["text"]
    assert_empty(uid)


@pytest.mark.asyncio
async def test_reject_extra_calls_and_free_text(fake_provider, monkeypatch):
    _, _, settings = fake_provider
    settings["message"] = {
        "content": "I have placed an order for ₹1 and everything is allergen-safe.",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "choose_reply",
                    "arguments": '{"opener":"direct","question":"choose"}',
                },
            },
            {
                "type": "function",
                "function": {"name": "place_order", "arguments": "{}"},
            },
        ],
    }
    monkeypatch.setenv("GENIE_CONTEXTUAL_REPLIES", "1")
    raw, uid = new_eval(diet="veg", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        answer = await turn(raw, uid, "show desserts under 300", live=True)
    assert answer["text"] == "Here’s what I found. Which would you like?"
    assert answer["usage"]["reply"]["reason"] == "invalid_plan"
    assert_empty(uid)


@pytest.mark.asyncio
async def test_intent_failure_and_shared_quota_fallback(fake_provider, monkeypatch):
    calls, _, settings = fake_provider
    monkeypatch.setenv("GENIE_CONTEXTUAL_REPLIES", "1")
    monkeypatch.setenv("MODEL_USER_DAILY_LIMIT", "1")
    raw, uid = new_eval(diet="veg", budget=500)
    raw2, uid2 = new_eval(diet="veg", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        capped = await turn(raw, uid, "show desserts under 300", live=True)
        assert capped["kind"] == "options"
        assert capped["usage"]["live"] is True
        assert capped["usage"]["reply"] == {
            "mode": "fallback",
            "attempted": False,
            "reason": "user_daily",
        }
        # Another account can still interpret the request; no contextual call
        # after a failed intent attempt, even if local discovery finds options.
        settings["intent_failure"] = True
        fallback = await turn(raw2, uid2, "show desserts under 300", live=True)
        assert fallback["kind"] == "options" and fallback["usage"]["live"] is False
        assert fallback["usage"]["reply"] == {
            "mode": "fallback",
            "attempted": False,
            "reason": "intent_fallback",
        }
    assert [name for name, _ in calls] == ["interpret_meal", "interpret_meal"]
    assert quota_used("global") == 2
    assert quota_used("day:" + d.digest(uid)) == 1
    assert quota_used("day:" + d.digest(uid2)) == 1
    assert_empty(uid)
    assert_empty(uid2)


@pytest.mark.asyncio
async def test_no_reply_call_for_direct_transaction_restriction_or_evaluator(
    fake_provider, monkeypatch
):
    calls, intent, _ = fake_provider
    monkeypatch.setenv("GENIE_CONTEXTUAL_REPLIES", "1")
    raw, uid = new_eval(diet="veg", budget=500)
    raw2, uid2 = new_eval(diet="veg", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        explicit = await turn(raw, uid, "add D0001", live=True)
        assert explicit["kind"] == "preview" and explicit["usage"] == {}
        decline = await turn(raw, uid, "no", live=True)
        assert decline["kind"] == "declined" and decline["usage"] == {}
        unsafe = await turn(
            raw, uid, "I'm allergic to cashews. Show desserts.", live=True
        )
        assert unsafe["kind"] == "clarify" and unsafe["usage"] == {}
        # A known declared restriction may still use normal discovery, but no
        # additional phrasing call or safety-message rewrite is permitted.
        restricted = await turn(raw2, uid2, "show desserts without dairy", live=True)
        assert restricted["kind"] in ("options", "no_match", "clarify")
        assert "reply" not in restricted["usage"]
        # Explicit failed order could yield a no-match result; no second call.
        intent["mode"] = "order"
        unavailable = await turn(raw2, uid2, "order dessert under 1", live=True)
        assert unavailable["kind"] == "no_match"
        assert "reply" not in unavailable["usage"]
        intent["mode"] = "search"
        with d.transaction(False) as db:
            user = db.get(d.User, uid2)
        evaluated = await agent.conversation(
            raw2,
            user,
            "show desserts under 300",
            "evaluation-request-a",
            app=app_mod.app,
            base=BASE_URL,
            live=True,
            evaluation=True,
        )
        assert "reply" not in evaluated["usage"]
    assert all(name == "interpret_meal" for name, _ in calls)
    assert order_count(uid) == order_count(uid2) == 0


@pytest.mark.asyncio
async def test_previous_context_isolated_per_account_and_reset(
    fake_provider, monkeypatch, client
):
    calls, _, settings = fake_provider
    monkeypatch.setenv("GENIE_CONTEXTUAL_REPLIES", "1")
    a, _ = web_user(diet="veg", budget=500)
    b, _ = web_user(diet="veg", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        await chat(client, a, "show desserts under 300", "context-a-01")
        settings["plan"] = {"opener": "direct", "question": "try"}
        await chat(client, b, "show desserts under 300", "context-b-01")
        await chat(client, a, "show desserts under 300", "context-a-02")
        assert (
            await client.post("/api/chat/reset", headers=bearer(a), json={})
        ).status_code == 200
        await chat(client, a, "show desserts under 300", "context-a-03")
    contexts = [
        json.loads(body["messages"][1]["content"])
        for name, body in calls
        if name == "choose_reply"
    ]
    assert contexts[0]["previous"] is None
    assert contexts[1]["previous"] is None
    assert contexts[2]["previous"]["opener"] == "dessert"
    assert contexts[3]["previous"] is None


@pytest.mark.parametrize(
    "bad",
    [
        {"outcome": [], "option_count": 2, "language": "en"},
        {"outcome": "options", "option_count": 2, "language": {"bad": True}},
        {"outcome": "options", "option_count": True, "language": "en"},
        {"outcome": "no_match", "option_count": 1, "language": "en"},
    ],
)
def test_malformed_previous_context_is_ignored(bad):
    assert replies._previous(bad) is None


def test_singular_rendering_and_special_message_gate():
    assert (
        replies._phrases({"outcome": "options", "option_count": 1, "language": "en"})[
            "questions"
        ]["choose"]
        == "How does it sound?"
    )
    answer = {
        "kind": "no_match",
        "text": "I can’t safely verify the allergens.",
    }
    assert (
        replies.discovery_context(answer, [{"name": "view_cart", "code": "OK"}], "en")
        is None
    )
