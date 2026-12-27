"""P1 strict wire decoder, evidence verifier and injectable interpreter adapter.

This module is pure and provider-agnostic. It never imports production DB, MCP,
FastAPI, LangGraph or HTTP clients, never calls a live model, never retries an
adapter call, and never executes or authorizes a proposed act. Server-owned
state and policy remain authoritative elsewhere.

Raw JSON text/bytes are the untrusted provider representation and reject
duplicate keys, oversized input, excessive nesting, non-finite numbers and
unsupported integer ranges. Pre-parsed mappings/instances are explicit trusted
adapter representations (duplicate-key ambiguity is not representable in a
parsed mapping); they still undergo the same size, depth, finite-number,
JSON-shape and complete model revalidation checks. Typed instances are never
trusted merely because their class matches.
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
MAX_INT_DIGITS = 18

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
    "number_too_large": "A numeric value exceeds the supported JSON range.",
    "nesting_too_deep": "The proposal JSON is nested too deeply.",
    "invalid_encoding": "The proposal text is not valid UTF-8.",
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
    "number_too_large": "decode",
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
    if type(code) is not str or code not in _SAFE_MESSAGES:
        code = "invalid_response"
    default_stage = _DEFAULT_STAGES[code]
    safe_stage = (
        stage if type(stage) is str and stage in _DEFAULT_STAGES.values()
        else default_stage
    )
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


def _validate_json_compatible(value, *, max_chars, shape_code):
    """Validate pre-parsed data with the same bounded JSON shape rules."""
    active = set()
    total = [0]

    def add(amount):
        total[0] += amount
        if total[0] > max_chars:
            raise _StrictJSONError("oversized_output")

    def valid_unicode(text):
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise _StrictJSONError("invalid_encoding") from None

    def walk(node, depth):
        if type(node) is dict or type(node) is list:
            if depth + 1 > MAX_JSON_DEPTH:
                raise _StrictJSONError("nesting_too_deep")
        elif depth > MAX_JSON_DEPTH:
            raise _StrictJSONError("nesting_too_deep")
        if node is None:
            add(4)
            return
        if type(node) is bool:
            add(5 if node else 4)
            return
        if type(node) is int:
            if abs(node) >= 10**MAX_INT_DIGITS:
                raise _StrictJSONError("number_too_large")
            add(len(str(node)))
            return
        if type(node) is float:
            if not math.isfinite(node):
                raise _StrictJSONError("non_finite_number")
            add(len(json.dumps(node)))
            return
        if type(node) is str:
            if len(node) > max_chars:
                raise _StrictJSONError("oversized_output")
            valid_unicode(node)
            add(len(json.dumps(node, ensure_ascii=False)))
            return
        if type(node) is list:
            if id(node) in active:
                raise _StrictJSONError(shape_code)
            active.add(id(node))
            add(2)
            for index, item in enumerate(node):
                if index:
                    add(1)
                walk(item, depth + 1)
            active.remove(id(node))
            return
        if type(node) is dict:
            if id(node) in active:
                raise _StrictJSONError(shape_code)
            active.add(id(node))
            add(2)
            first = True
            for key, item in node.items():
                if type(key) is not str:
                    raise _StrictJSONError(shape_code)
                if len(key) > max_chars:
                    raise _StrictJSONError("oversized_output")
                valid_unicode(key)
                if not first:
                    add(1)
                first = False
                add(len(json.dumps(key, ensure_ascii=False)) + 1)
                walk(item, depth + 1)
            active.remove(id(node))
            return
        raise _StrictJSONError(shape_code)

    try:
        walk(value, 0)
    except _StrictJSONError as exc:
        return make_failure(exc.code)
    except Exception:  # noqa: BLE001 - hostile pre-parsed structures fail closed
        return make_failure(shape_code)
    return None


def _strict_loads(text, *, max_chars, shape_code):
    """Strict JSON parse returning (value, failure-or-None)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return None, make_failure("invalid_encoding")
    if not text.strip():
        return None, make_failure("empty_output")

    def reject_constant(token):
        raise _StrictJSONError("non_finite_number")

    def bounded_int(token):
        digits = token.removeprefix("-")
        if len(digits) > MAX_INT_DIGITS:
            raise _StrictJSONError("number_too_large")
        try:
            return int(token)
        except (ValueError, OverflowError):
            raise _StrictJSONError("number_too_large")

    def finite_float(token):
        if len(token) > 64:
            raise _StrictJSONError("non_finite_number")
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
            parse_int=bounded_int,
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
    except (ValueError, OverflowError, TypeError):
        return None, make_failure("malformed_json")
    except Exception:  # noqa: BLE001 - parser boundary sanitizes all failures
        return None, make_failure("malformed_json")
    if _json_depth(value) > MAX_JSON_DEPTH:
        return None, make_failure("nesting_too_deep")
    failure = _validate_json_compatible(
        value, max_chars=max_chars, shape_code=shape_code,
    )
    if failure is not None:
        return None, failure
    return value, None


def _validate_proposal_object(value):
    if not isinstance(value, dict):
        return make_failure("non_object_json")
    failure = _validate_json_compatible(
        value,
        max_chars=MAX_ARGUMENTS_CHARS,
        shape_code="invalid_proposal",
    )
    if failure is not None:
        return failure
    if "schema_version" in value:
        schema_version = value["schema_version"]
        if type(schema_version) is not int or schema_version != tt.SCHEMA_VERSION:
            return make_failure("invalid_schema_version")
    try:
        return tt.ProposedTurnV1.model_validate(value)
    except (ValidationError, TypeError, ValueError):
        return make_failure("invalid_proposal")
    except Exception:  # noqa: BLE001 - invalid data always yields a typed failure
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
    if isinstance(raw, str):
        if len(raw) > MAX_ARGUMENTS_CHARS:
            return make_failure("oversized_output")
        value, failure = _strict_loads(
            raw, max_chars=MAX_ARGUMENTS_CHARS, shape_code="invalid_proposal",
        )
        if failure is not None:
            return failure
        if not isinstance(value, dict):
            return make_failure("non_object_json")
        return _validate_proposal_object(value)
    if isinstance(raw, dict):
        return _validate_proposal_object(raw)
    return make_failure("invalid_arguments")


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
        value, failure = _strict_loads(
            raw, max_chars=MAX_OUTPUT_CHARS, shape_code="invalid_response",
        )
        if failure is not None:
            return None, failure
        if not isinstance(value, dict):
            return None, make_failure("non_object_json")
        return value, None
    if isinstance(raw, dict):
        failure = _validate_json_compatible(
            raw,
            max_chars=MAX_OUTPUT_CHARS,
            shape_code="invalid_response",
        )
        if failure is not None:
            return None, failure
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
        return decode_proposal_json(arguments)
    return make_failure("invalid_arguments")


def validate_tool_arguments(raw, *, tool_name):
    """Validate the bounded provider envelope and return its single argument payload.

    Schema-specific argument decoding remains a separate pure step. Both the
    frozen proposal wire format and the compact conversation bridge share
    these exact checks; neither can silently accept a weaker envelope.
    """
    envelope, failure = _decode_envelope(raw)
    if failure is not None:
        return failure

    choices = envelope.get("choices")
    if type(choices) is not list or len(choices) != 1:
        return make_failure("invalid_response")
    choice = choices[0]
    if not isinstance(choice, dict):
        return make_failure("invalid_response")
    if "index" in choice and (
        type(choice["index"]) is not int or choice["index"] != 0
    ):
        return make_failure("invalid_response")
    message = choice.get("message")
    if not isinstance(message, dict):
        return make_failure("invalid_response")
    if message.get("role") != "assistant":
        return make_failure("invalid_response")

    finish_reason = choice.get("finish_reason")
    refusal = message.get("refusal")
    if refusal is not None and refusal is not False and refusal != "":
        return make_failure("refusal")
    if finish_reason == "content_filter":
        return make_failure("refusal")
    if finish_reason == "length":
        return make_failure("truncated_output")
    if finish_reason != "tool_calls":
        return make_failure("invalid_response")

    content = message.get("content")
    if content is not None and content != "":
        if type(content) is str:
            return make_failure("no_tool_call")
        return make_failure("invalid_response")

    # A legacy function call alongside the new envelope is a second,
    # unsupported instruction channel, even when its value is empty.
    if message.get("function_call") is not None:
        return make_failure("invalid_response")

    if "tool_calls" not in message or message.get("tool_calls") is None:
        return make_failure("empty_output")
    tool_calls = message["tool_calls"]
    if type(tool_calls) is not list:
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
    if function.get("name") != tool_name:
        return make_failure("wrong_function")
    if "arguments" not in function or function.get("arguments") is None:
        return make_failure("missing_arguments")
    return function["arguments"]


def decode_wire_output(raw):
    """Validate one provider response envelope and decode its single tool call."""
    arguments = validate_tool_arguments(raw, tool_name=tt.TOOL_NAME)
    if isinstance(arguments, tt.InterpretationFailure):
        return arguments
    return _decode_arguments(arguments)


def decode_tool_object(raw, *, tool_name):
    """Decode a live function-call JSON object before schema-specific validation.

    Live provider arguments must be JSON text, not an already parsed mapping.
    The shared strict JSON parser applies the same bounds, duplicate-key,
    Unicode, shape, finite-number and nesting checks as P1.
    """
    arguments = validate_tool_arguments(raw, tool_name=tool_name)
    if isinstance(arguments, tt.InterpretationFailure):
        return arguments
    if type(arguments) is not str:
        return make_failure("invalid_arguments")
    if len(arguments) > MAX_ARGUMENTS_CHARS:
        return make_failure("oversized_output")
    value, failure = _strict_loads(
        arguments, max_chars=MAX_ARGUMENTS_CHARS, shape_code="invalid_proposal",
    )
    if failure is not None:
        return failure
    if not isinstance(value, dict):
        return make_failure("non_object_json")
    return value


def _plain_instance(value):
    """Bounded defensive conversion of corrupted typed objects to JSON data.

    Validate before any recursive serializer/deepcopy; every model and
    container participates in the same depth and active-path cycle fence.
    Shared acyclic nested values are allowed, but visits are bounded even
    when a DAG expands to many repeated entries. The regular JSON validator
    separately enforces serialized size, finite numbers and Unicode.
    """
    active = set()
    remaining = MAX_OUTPUT_CHARS

    def walk(node, depth):
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            raise ValueError("Typed object exceeds traversal budget.")
        model = isinstance(node, BaseModel)
        container = type(node) in (list, tuple, dict)
        if not (model or container):
            if type(node) not in (str, int, float, bool, type(None)):
                raise ValueError("Unexpected model value.")
            return node
        if depth >= MAX_JSON_DEPTH or id(node) in active:
            raise ValueError("Cyclic or deeply nested typed object.")
        marker = id(node)
        active.add(marker)
        try:
            if model:
                data = node.__dict__
                fields = type(node).model_fields
                if (type(data) is not dict or len(data) > len(fields)
                    or set(data) - fields.keys() or node.__pydantic_extra__):
                    raise ValueError("Unexpected model field.")
                return {key: walk(data[key], depth + 1) for key in fields if key in data}
            if len(node) > remaining:
                raise ValueError("Typed object exceeds traversal budget.")
            if type(node) is dict:
                if any(type(key) is not str for key in node):
                    raise ValueError("Unexpected mapping key.")
                return {key: walk(item, depth + 1) for key, item in node.items()}
            return [walk(item, depth + 1) for item in node]
        finally:
            active.remove(marker)

    return walk(value, 0)


def _revalidate_proposal_instance(proposal):
    if type(proposal) is not tt.ProposedTurnV1:
        return None, make_failure("invalid_proposal")
    try:
        data = _plain_instance(proposal)
    except Exception:  # noqa: BLE001 - malformed model instance fails closed
        return None, make_failure("invalid_proposal")
    validated = _validate_proposal_object(data)
    if isinstance(validated, tt.InterpretationFailure):
        return None, validated
    return validated, None


def _revalidate_failure_instance(failure):
    if type(failure) is not tt.InterpretationFailure:
        return None
    try:
        data = _plain_instance(failure)
        if _validate_json_compatible(
            data, max_chars=MAX_OUTPUT_CHARS, shape_code="invalid_response",
        ) is not None:
            return None
        return tt.InterpretationFailure.model_validate(data)
    except Exception:  # noqa: BLE001 - malformed failure object fails closed
        return None


def _validated_context(minimal_context):
    if minimal_context is None:
        return None, None
    if type(minimal_context) is tt.MinimalTurnContext:
        try:
            data = _plain_instance(minimal_context)
        except Exception:  # noqa: BLE001 - malformed context instance fails closed
            return None, make_failure("invalid_input")
    elif isinstance(minimal_context, tt.MinimalTurnContext):
        return None, make_failure("invalid_input")
    elif type(minimal_context) is dict:
        # Validate raw mappings before copying/constructing models, so an
        # arbitrary cyclic or overlarge input cannot trigger recursive copy.
        data = minimal_context
    else:
        return None, make_failure("invalid_input")
    failure = _validate_json_compatible(
        data,
        max_chars=MAX_OUTPUT_CHARS,
        shape_code="invalid_input",
    )
    if failure is not None:
        return None, make_failure("invalid_input")
    try:
        return tt.MinimalTurnContext.model_validate(data), None
    except (ValidationError, TypeError, ValueError):
        return None, make_failure("invalid_input")
    except Exception:  # noqa: BLE001 - invalid context always fails closed
        return None, make_failure("invalid_input")


def _adapter_context(context):
    """Keep canonical source state server-side; adapters get no legacy residual."""
    if context is None or context.browse is None or context.browse.legacy is None:
        return context
    return context.model_copy(update={
        "browse": context.browse.model_copy(update={"legacy": None}),
    })


def _iter_evidence(value):
    if isinstance(value, tt._EvidenceBase):
        yield value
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
    validated, failure = _revalidate_proposal_instance(proposal)
    if failure is not None:
        return failure
    if type(original_text) is not str:
        return make_failure("evidence_not_grounded")
    try:
        original_text.encode("utf-8")
    except UnicodeEncodeError:
        return make_failure("evidence_not_grounded")
    haystack = _normalize_evidence_text(original_text)
    for item in _iter_evidence(validated):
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
    if type(current_text) is not str:
        return make_failure("invalid_input")
    context, failure = _validated_context(minimal_context)
    if failure is not None:
        return failure
    try:
        request_model = tt.InterpretRequest.model_validate(
            {"current_text": current_text, "minimal_context": context}
        )
    except (ValidationError, TypeError, ValueError):
        return make_failure("invalid_input")
    except Exception:  # noqa: BLE001 - invalid input always yields typed failure
        return make_failure("invalid_input")

    if adapter is None:
        return make_failure("configuration")

    request = AdapterRequest(
        request_model.current_text,
        _adapter_context(request_model.minimal_context),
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

    try:
        if isinstance(output, tt.InterpretationFailure):
            validated_failure = _revalidate_failure_instance(output)
            if validated_failure is None:
                return make_failure("invalid_response")
            return make_failure(
                validated_failure.code,
                stage=validated_failure.stage,
                http_status=validated_failure.http_status,
            )
        if isinstance(output, tt.ProposedTurnV1):
            proposal, failure = _revalidate_proposal_instance(output)
            if failure is not None:
                return failure
        elif isinstance(output, BaseModel):
            return make_failure("invalid_response")
        else:
            decoded = decode_wire_output(output)
            if isinstance(decoded, tt.InterpretationFailure):
                return decoded
            proposal = decoded
    except Exception:  # noqa: BLE001 - malformed adapter data fails closed
        return make_failure("invalid_response")

    evidence_failure = verify_turn_evidence(
        proposal,
        request_model.current_text,
    )
    if evidence_failure is not None:
        return evidence_failure
    return proposal
