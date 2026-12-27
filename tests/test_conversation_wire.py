"""Strict live bridge envelope, presentation-only language and actual chat tests."""
# ruff: noqa: F811 - imported pytest fixture names are test parameters

import json
from uuid import uuid4

import httpx
import pytest

from genie import conversation_runtime as runtime
from tests.test_conversation_runtime import ask, chat  # noqa: F401 - registered fixture


def envelope(operation="set_total", subject="", value=2):
    return {
        "model": "deepseek-flash",
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "interpret_turn",
                                "arguments": json.dumps(
                                    {
                                        "operation": operation,
                                        "subject": subject,
                                        "value": value,
                                    }
                                ),
                            },
                        }
                    ],
                },
            }
        ],
    }


def provider_bytes(operation, subject, value, shape="valid"):
    data = envelope(operation, subject, value)
    message = data["choices"][0]["message"]
    function = message["tool_calls"][0]["function"]
    if shape == "wrong_role":
        message["role"] = "user"
    elif shape == "missing_role":
        message.pop("role")
    elif shape == "legacy_function":
        message["function_call"] = {}
    elif shape == "empty_list":
        message["content"] = []
    elif shape == "empty_dict":
        message["content"] = {}
    elif shape == "zero":
        message["content"] = 0
    elif shape == "false":
        message["content"] = False
    elif shape == "wrong_index":
        data["choices"][0]["index"] = False
    elif shape == "wrong_name":
        function["name"] = "other"
    elif shape == "arguments_object":
        function["arguments"] = {
            "operation": operation,
            "subject": subject,
            "value": value,
        }
    elif shape == "duplicate_arguments":
        function["arguments"] = (
            f'{{"operation":"{operation}","subject":"{subject}","value":9,"value":{value}}}'
        )
    elif shape == "large_arguments":
        function["arguments"] += " " * 8193
    elif shape == "nonfinite_arguments":
        function["arguments"] = (
            f'{{"operation":"{operation}","subject":"{subject}","value":NaN}}'
        )
    elif shape == "length":
        data["choices"][0]["finish_reason"] = "length"
    elif shape == "refusal":
        message["refusal"] = "refused"
    raw = json.dumps(data).encode()
    if shape == "duplicate_outer_role":
        raw = raw.replace(
            b'"role": "assistant"', b'"role": "user", "role": "assistant"'
        )
    elif shape == "duplicate_outer_choices":
        raw = raw.replace(b'"choices": [', b'"choices": [], "choices": [', 1)
    elif shape == "oversized_envelope":
        raw += b" " * 20000
    return raw


MALFORMED = [
    ("wrong_role", "invalid_response"),
    ("missing_role", "invalid_response"),
    ("legacy_function", "invalid_response"),
    ("empty_list", "invalid_response"),
    ("empty_dict", "invalid_response"),
    ("zero", "invalid_response"),
    ("false", "invalid_response"),
    ("wrong_index", "invalid_response"),
    ("wrong_name", "wrong_function"),
    ("arguments_object", "invalid_arguments"),
    ("duplicate_arguments", "duplicate_key"),
    ("duplicate_outer_role", "duplicate_key"),
    ("duplicate_outer_choices", "duplicate_key"),
    ("large_arguments", "oversized_output"),
    ("nonfinite_arguments", "non_finite_number"),
    ("length", "truncated_output"),
    ("refusal", "refusal"),
    ("oversized_envelope", "oversized_output"),
]


@pytest.mark.parametrize("shape,code", MALFORMED)
def test_strict_compact_decoder_returns_typed_sanitized_failure(shape, code):
    with pytest.raises(runtime.BridgeDecodeError) as error:
        runtime.decode(provider_bytes("set_total", "", 2, shape))
    assert error.value.failure.code == code
    assert str(error.value) == code  # no provider text/evidence exposed


def test_valid_wire_and_presentation_language_grounded_in_text_only():
    assert runtime.decode(provider_bytes("set_total", "", 2)).value == 2
    assert runtime.decode(envelope()).value == 2
    assert runtime.presentation_language("kuch meetha hai kya 180 ke under") == "mixed"
    assert runtime.presentation_language("180 ke under") == "mixed"
    assert runtime.presentation_language("कुछ मीठा दिखाओ") == "hi"
    assert runtime.presentation_language("under 150") == "en"
    assert runtime.presentation_language("150") == "und"


@pytest.fixture
def provider_http(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://provider.example.test")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setenv("MODEL_DAILY_LIMIT", "100")
    monkeypatch.setenv("MODEL_USER_DAILY_LIMIT", "100")
    monkeypatch.delenv("GENIE_CONTEXTUAL_REPLIES", raising=False)
    pending = []
    calls = []
    attempts = []
    original = httpx.AsyncClient.post

    async def mocked(client, url, **kwargs):
        if str(url).startswith("https://"):
            assert str(url) == "https://provider.example.test/chat/completions"
            body = kwargs["json"]
            assert body["tools"][0]["function"]["name"] == "interpret_turn", body
            assert pending, body
            calls.append(body["messages"][-1]["content"])
            return httpx.Response(
                200,
                request=httpx.Request("POST", str(url)),
                content=pending.pop(0),
                headers={"Content-Type": "application/json"},
            )
        return await original(client, url, **kwargs)

    async def denied_async(transport, request):
        attempts.append(request.url.host)
        raise AssertionError("Unexpected external HTTP request")

    def denied_sync(transport, request):
        attempts.append(request.url.host)
        raise AssertionError("Unexpected external HTTP request")

    monkeypatch.setattr(httpx.AsyncClient, "post", mocked)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", denied_async)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", denied_sync)
    yield pending, calls
    assert not attempts and not pending


# Actual provider response bytes enter the exact shared request_tool boundary,
# rather than returning an already-typed object and bypassing the decoder.
@pytest.mark.parametrize("mode", ["verified", "full"])
@pytest.mark.parametrize("shape,code", MALFORMED)
async def test_malformed_provider_edit_fails_closed(
    chat, provider_http, monkeypatch, mode, shape, code
):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    responses, calls = provider_http
    assert (await ask(chat, "add D0001"))["kind"] == "preview"
    before = (await chat.get("/api/cart")).json()
    responses.append(provider_bytes("set_total", "", 2, shape))
    result = await ask(chat, "make it two")
    assert result["kind"] == "clarify", result
    assert result["usage"]["conversation_path"] == "edit_clarify", result
    assert result["usage"]["decode_failure"] == code, result
    assert result["usage"]["live"] is False, result
    after = (await chat.get("/api/cart")).json()
    assert after["items"] == before["items"] and after["revision"] == before["revision"]
    assert (await ask(chat, "yes"))["kind"] == "clarify"
    assert not (await chat.get("/api/orders")).json()
    assert calls == ["make it two"]


@pytest.mark.parametrize("mode", ["reads", "verified", "full"])
@pytest.mark.parametrize(
    "shape,code", [*MALFORMED[:8], ("duplicate_outer_role", "duplicate_key")]
)
async def test_malformed_provider_read_uses_one_grounded_legacy_fallback(
    chat, provider_http, monkeypatch, mode, shape, code
):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    responses, calls = provider_http
    before = (await chat.get("/api/cart")).json()
    responses.append(provider_bytes("browse", "dosa", 300, shape))
    result = await ask(chat, "show dosa under 300")
    assert result["usage"]["conversation_path"] == "read_fallback", result
    assert result["usage"]["decode_failure"] == code, result
    assert result["usage"]["live"] is False, result
    assert result["options"] and all(
        "dosa" in row["name"].casefold() and row["price"] < 300
        for row in result["options"]
    )
    assert (await chat.get("/api/cart")).json() == before
    assert calls == ["show dosa under 300"]


@pytest.mark.parametrize("mode", ["reads", "verified", "full"])
async def test_verified_read_keeps_current_hinglish_presentation_and_english_refinement(
    chat, provider_http, monkeypatch, mode
):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    responses, calls = provider_http
    before = (await chat.get("/api/cart")).json()
    for prompt, operation, subject, price, hinglish in [
        ("kuch meetha hai kya 180 ke under", "browse", "Desserts", 180, True),
        ("under 150", "refine", "", 150, False),
        ("180 ke under", "refine", "", 180, True),
    ]:
        responses.append(provider_bytes(operation, subject, price))
        result = await ask(chat, prompt)
        assert result["usage"]["conversation_path"] == "verified_read", result
        assert result["options"] and all(
            row["cuisine"] == "Desserts" and row["price"] < price
            for row in result["options"]
        )
        assert (result["text"] == "Yeh options kaise hain?") is hinglish, result
        assert (await chat.get("/api/cart")).json() == before
    assert calls == ["kuch meetha hai kya 180 ke under", "under 150", "180 ke under"]


@pytest.mark.parametrize("mode", ["verified", "full"])
async def test_valid_provider_edit_applies_once_after_strict_wire_validation(
    chat, provider_http, monkeypatch, mode
):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    responses, calls = provider_http
    assert (await ask(chat, "add D0001"))["kind"] == "preview"
    responses.append(provider_bytes("set_total", "", 2))
    request_id = uuid4().hex
    result = await ask(chat, "make it two", request_id)
    assert result["usage"]["conversation_path"] == "verified_quantity", result
    assert result["kind"] == "preview"
    after = (await chat.get("/api/cart")).json()
    assert after["items"][0]["quantity"] == 2
    await ask(chat, "make it two", request_id)
    assert (await chat.get("/api/cart")).json() == after
    assert not (await chat.get("/api/orders")).json()
    assert calls == ["make it two"]
