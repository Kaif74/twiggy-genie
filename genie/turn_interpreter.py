"""P1 strict wire decoder, evidence verifier and injectable interpreter adapter.

This module is pure and provider-agnostic. It never imports production DB, MCP,
FastAPI, LangGraph or HTTP clients, never calls a live model, never retries an
adapter call, and never executes or authorizes a proposed act. Server-owned
state and policy remain authoritative elsewhere.
"""

from __future__ import annotations

import copy
import json
import math
import unicodedata

from pydantic import BaseModel, ValidationError

import genie.turn_types as tt

MAX_OUTPUT_CHARS = 16_384
MAX_ARGUMENTS_CHARS = 8_192
MAX_JSON_DEPTH = 16

_SAFE_MESSAGES = {
    "invalid_input": "The interpreter input is invalid.",
    "configuration": "The turn interpreter is not configured.",
    "timeout": "The model provider deadline was exceeded.",
    "provider_auth": "The model provider rejected authentication.",
    "provider_rate_limited": "The model provider rate limit was reached.",
    "provider_bad_request": "The model provider rejected the request.",
    "provider_unavailable": "The model provider is unavailable.",
    "provider_http_error": "The model provider returned an unexpected error.",
    "adapter_error": "The turn adapter failed.",
    "replay_miss": "No replayed response matches this input.",
    "empty_output": "The model returned no tool call.",
    "malformed_json": "The proposal arguments are not valid JSON.",
    "trailing_json": "The proposal arguments contain trailing JSON content.",
    "duplicate_key": "The proposal JSON contains duplicate keys.",
    "non_finite_number": "The proposal JSON contains a non-finite number.",
    "nesting_too_deep": "The proposal JSON is nested too deeply.",
    "invalid_encoding": "The proposal bytes are not valid UTF-8.",
    "non_object_json": "The proposal JSON must be an object.",
    "oversized_output": "The proposal output exceeds the allowed size.",
    "invalid_proposal": "The proposed turn does not match the frozen contract.",
    "invalid_schema_version": "The proposed turn schema version is unsupported.",
    "wrong_function": "The model called an unsupported function.",
    "multiple_tool_calls": "The model returned multiple tool calls.",
    "missing_arguments": "The tool call is missing arguments.",
    "invalid_arguments": "The tool call arguments have an unsupported type.",
    "invalid_response": "The model response envelope is malformed.",
    "no_tool_call": "The model answered without a tool call.",
    "refusal": "The model refused to propose a turn.",
    "truncated_output": "The model output was truncated.",
    "evidence_not_grounded": "Proposed evidence is not grounded in the original text.",
}

_DEFAULT_STAGES = {
    "invalid_input": "input",
    "configuration": "config",
    "timeout": "transport",
    "provider_auth": "transport",
    "provider_rate_limited": "transport",
    "provider_bad_request": "transport",
    "provider_unavailable": "transport",
    "provider_http_error": "transport",
    "adapter_error": "adapter",
    "replay_miss": "replay",
    "empty_output": "decode",
    "malformed_json": "decode",
    "trailing_json": "decode",
    "duplicate_key": "decode",
    "non_finite_number": "decode",
    "nesting_too_deep": "decode",
    "invalid_encoding": "decode",
    "non_object_json": "decode",
    "oversized_output": "decode",
    "invalid_proposal": "validation",
    "invalid_schema_version": "validation",
    "wrong_function": "decode",
    "multiple_tool_calls": "decode",
    "missing_arguments": "decode",
    "invalid_arguments": "decode",
    "invalid_response": "decode",
    "no_tool_call": "decode",
    "refusal": "decode",
    "truncated_output": "decode",
    "evidence_not_grounded": "evidence",
}


class AdapterError(Exception):
    """Base class for typed adapter failures carrying no raw provider text."""


class AdapterConfigurationError(AdapterError):
    """Raised when no usable provider adapter is configured."""


class AdapterTimeoutError(AdapterError):
    """Raised when the provider transport times out."""


class AdapterHTTPError(AdapterError):
    """Raised when the provider returns an HTTP error status."""

    def __init__(self, status, message="Provider HTTP error"):
        self.status = status
        self.status_code = status
        super().__init__(message)


class AdapterRequest:
    """Pure request handed to an injected adapter from validated input only."""

    __slots__ = ("current_text", "minimal_context")

    def __init__(self, current_text, minimal_context):
        self.current_text = current_text
        self.minimal_context = minimal_context


def make_failure(code, *, stage=None, http_status=None):
    """Build a sanitized typed failure; raw error text is never accepted."""
    if code not in _SAFE_MESSAGES:
        raise ValueError("Unknown interpretation failure code.")
    default_stage = _DEFAULT_STAGES[code]
    safe_stage = stage if stage in set(_DEFAULT_STAGES.values()) else default_stage
    safe_status = None
    if type(http_status) is int and 100 <= http_status <= 599:
        safe_status = http_status
    return tt.InterpretationFailure(
        code=code,
        stage=safe_stage,
        http_status=safe_status,
        message=_SAFE_MESSAGES[code],
    )


def classify_http_status(status):
    """Map an HTTP status to a bounded failure without leaking response text."""
    if type(status) is not int or not (100 <= status <= 599):
        return make_failure("provider_http_error", stage="transport")
    if status in (401, 403):
        code = "provider_auth"
    elif status == 429:
        code = "provider_rate_limited"
    elif status == 408:
        code = "timeout"
    elif status in (400, 422):
        code = "provider_bad_request"
    elif status >= 500:
        code = "provider_unavailable"
    else:
        code = "provider_http_error"
    return make_failure(code, stage="transport", http_status=status)


class MockAdapter:
    """Deterministic adapter that returns or raises one pre-supplied result."""

    def __init__(self, response):
        self._response = response
        self.calls = 0

    def propose(self, request):
        self.calls += 1
        if isinstance(self._response, BaseException):
            raise self._response
        return copy.deepcopy(self._response)


class ReplayAdapter:
    """Offline exact-input replay adapter with no network or fallback provider."""

    def __init__(self, responses):
        self._responses = dict(responses)
        self.calls = 0

    def propose(self, request):
        self.calls += 1
        text = request.current_text
        if text not in self._responses:
            return make_failure("replay_miss")
        return copy.deepcopy(self._responses[text])


class NoProviderAdapter:
    """Explicit default-OFF adapter that always reports missing configuration."""

    def __init__(self):
        self.calls = 0

    def propose(self, request):
        self.calls += 1
        raise AdapterConfigurationError("No provider adapter is configured.")


class _StrictJSONError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _json_depth(node, current=0):
    if isinstance(node, dict):
        current += 1
        if current > MAX_JSON_DEPTH:
            return current
        for value in node.values():
            depth = _json_depth(value, current)
            if depth > MAX_JSON_DEPTH:
                return depth
        return current
    if isinstance(node, list):
        current += 1
        if current > MAX_JSON_DEPTH:
            return current
        for value in node:
            depth = _json_depth(value, current)
            if depth > MAX_JSON_DEPTH:
                return depth
        return current
    return current


def _strict_loads(text):
    """Strict JSON parse returning (value, failure-or-None)."""
    if not text.strip():
        return None, make_failure("empty_output")

    def reject_constant(token):
        raise _StrictJSONError("non_finite_number")

    def finite_float(token):
        try:
            value = float(token)
        except (ValueError, OverflowError):
            raise _StrictJSONError("non_finite_number")
        if not math.isfinite(value):
            raise _StrictJSONError("non_finite_number")
        return value

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise _StrictJSONError("duplicate_key")
            result[key] = value
        return result

    try:
        value = json.loads(
            text,
            parse_constant=reject_constant,
            parse_float=finite_float,
            object_pairs_hook=unique_object,
        )
    except _StrictJSONError as exc:
        return None, make_failure(exc.code)
    except json.JSONDecodeError as exc:
        if exc.msg == "Extra data":
            return None, make_failure("trailing_json")
        return None, make_failure("malformed_json")
    except RecursionError:
        return None, make_failure("nesting_too_deep")
    if _json_depth(value) > MAX_JSON_DEPTH:
        return None, make_failure("nesting_too_deep")
    return value, None


def _validate_proposal_object(value):
    if not isinstance(value, dict):
        return make_failure("non_object_json")
    if "schema_version" in value:
        schema_version = value["schema_version"]
        if type(schema_version) is not int or schema_version != tt.SCHEMA_VERSION:
            return make_failure("invalid_schema_version")
    try:
        return tt.ProposedTurnV1.model_validate(value)
    except (ValidationError, TypeError, ValueError):
        return make_failure("invalid_proposal")


def decode_proposal_json(raw):
    """Decode strict proposal JSON into ProposedTurnV1 or a typed failure."""
    if isinstance(raw, (bytes, bytearray)):
        if len(raw) > MAX_ARGUMENTS_CHARS:
            return make_failure("oversized_output")
        try:
            raw = bytes(raw).decode("utf-8")
        except UnicodeDecodeError:
            return make_failure("invalid_encoding")
    elif isinstance(raw, dict):
        return _validate_proposal_object(raw)
    elif not isinstance(raw, str):
        return make_failure("invalid_arguments")

    if len(raw) > MAX_ARGUMENTS_CHARS:
        return make_failure("oversized_output")
    value, failure = _strict_loads(raw)
    if failure is not None:
        return failure
    if not isinstance(value, dict):
        return make_failure("non_object_json")
    return _validate_proposal_object(value)


def _decode_envelope(raw):
    if isinstance(raw, (bytes, bytearray)):
        if len(raw) > MAX_OUTPUT_CHARS:
            return None, make_failure("oversized_output")
        try:
            text = bytes(raw).decode("utf-8")
        except UnicodeDecodeError:
            return None, make_failure("invalid_encoding")
        raw = text
    if isinstance(raw, str):
        if len(raw) > MAX_OUTPUT_CHARS:
            return None, make_failure("oversized_output")
        value, failure = _strict_loads(raw)
        if failure is not None:
            return None, failure
        if not isinstance(value, dict):
            return None, make_failure("non_object_json")
        return value, None
    if isinstance(raw, dict):
        return raw, None
    return None, make_failure("invalid_response")


def _decode_arguments(arguments):
    if isinstance(arguments, str):
        if len(arguments) > MAX_ARGUMENTS_CHARS:
            return make_failure("oversized_output")
        if not arguments.strip():
            return make_failure("empty_output")
        return decode_proposal_json(arguments)
    if isinstance(arguments, dict):
        return _validate_proposal_object(arguments)
    return make_failure("invalid_arguments")


def decode_wire_output(raw):
    """Validate one provider response envelope and decode its single tool call."""
    envelope, failure = _decode_envelope(raw)
    if failure is not None:
        return failure

    choices = envelope.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        return make_failure("invalid_response")
    choice = choices[0]
    if not isinstance(choice, dict):
        return make_failure("invalid_response")
    message = choice.get("message")
    if not isinstance(message, dict):
        return make_failure("invalid_response")

    finish_reason = choice.get("finish_reason")
    refusal = message.get("refusal")
    if finish_reason == "content_filter" or (
        refusal is not None and refusal is not False and refusal != ""
    ):
        return make_failure("refusal")
    if finish_reason == "length":
        return make_failure("truncated_output")

    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return make_failure("no_tool_call")

    if "tool_calls" not in message or message.get("tool_calls") is None:
        return make_failure("empty_output")
    tool_calls = message["tool_calls"]
    if not isinstance(tool_calls, list):
        return make_failure("invalid_response")
    if len(tool_calls) == 0:
        return make_failure("empty_output")
    if len(tool_calls) > 1:
        return make_failure("multiple_tool_calls")

    call = tool_calls[0]
    if not isinstance(call, dict):
        return make_failure("invalid_response")
    if call.get("type") != "function":
        return make_failure("invalid_response")
    function = call.get("function")
    if not isinstance(function, dict):
        return make_failure("invalid_response")
    if function.get("name") != tt.TOOL_NAME:
        return make_failure("wrong_function")
    if "arguments" not in function or function.get("arguments") is None:
        return make_failure("missing_arguments")
    return _decode_arguments(function["arguments"])


def _iter_evidence(value):
    if isinstance(value, tt.Evidence):
        yield value
        return
    if isinstance(value, tt.ProposedTurnV1):
        for name in type(value).model_fields:
            yield from _iter_evidence(getattr(value, name))
        return
    if isinstance(value, BaseModel):
        for name in type(value).model_fields:
            yield from _iter_evidence(getattr(value, name))
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_evidence(item)


def _normalize_evidence_text(value):
    return unicodedata.normalize("NFKC", value).casefold()


def verify_turn_evidence(proposal, original_text):
    """Verify every nested evidence quote occurs in original text as claimed."""
    if not isinstance(proposal, tt.ProposedTurnV1):
        return make_failure("invalid_proposal")
    if not isinstance(original_text, str):
        return make_failure("evidence_not_grounded")
    haystack = _normalize_evidence_text(original_text)
    for item in _iter_evidence(proposal):
        needle = _normalize_evidence_text(item.quote)
        if not needle:
            return make_failure("evidence_not_grounded")
        occurrence = item.occurrence if item.occurrence is not None else 0
        start = 0
        index = -1
        step = max(1, len(needle))
        for _ in range(occurrence + 1):
            index = haystack.find(needle, start)
            if index == -1:
                break
            start = index + step
        if index == -1:
            return make_failure("evidence_not_grounded")
    return None


def interpret_turn(current_text, minimal_context, adapter):
    """Interpret one utterance via exactly one injected adapter call, no retry."""
    if not isinstance(current_text, str):
        return make_failure("invalid_input")
    if minimal_context is None:
        context = None
    elif isinstance(minimal_context, tt.MinimalTurnContext):
        context = minimal_context
    elif isinstance(minimal_context, dict):
        try:
            context = tt.MinimalTurnContext.model_validate(minimal_context)
        except (ValidationError, TypeError, ValueError):
            return make_failure("invalid_input")
    else:
        return make_failure("invalid_input")
    try:
        request_model = tt.InterpretRequest.model_validate(
            {"current_text": current_text, "minimal_context": context}
        )
    except (ValidationError, TypeError, ValueError):
        return make_failure("invalid_input")

    if adapter is None:
        return make_failure("configuration")

    request = AdapterRequest(
        request_model.current_text,
        request_model.minimal_context,
    )
    try:
        output = adapter.propose(request)
    except AdapterConfigurationError:
        return make_failure("configuration")
    except AdapterTimeoutError:
        return make_failure("timeout")
    except AdapterHTTPError as exc:
        status = getattr(exc, "status", None)
        if status is None:
            status = getattr(exc, "status_code", None)
        return classify_http_status(status)
    except Exception:  # noqa: BLE001 - adapter boundary sanitizes any runtime failure
        return make_failure("adapter_error")

    if isinstance(output, tt.InterpretationFailure):
        return make_failure(
            output.code,
            stage=output.stage,
            http_status=output.http_status,
        )
    if isinstance(output, tt.ProposedTurnV1):
        proposal = output
    elif isinstance(output, BaseModel):
        return make_failure("invalid_response")
    else:
        decoded = decode_wire_output(output)
        if isinstance(decoded, tt.InterpretationFailure):
            return decoded
        proposal = decoded

    evidence_failure = verify_turn_evidence(
        proposal,
        request_model.current_text,
    )
    if evidence_failure is not None:
        return evidence_failure
    return proposal
