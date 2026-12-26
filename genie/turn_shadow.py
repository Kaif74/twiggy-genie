"""P4 pure shadow comparison and redacted telemetry (no runtime hook).

Consumes inert P3 decisions and immutable observed legacy outcome snapshots;
returns a typed divergence classification without executing tools, mutating
state, calling a provider/network or echoing raw prompts/private values.
"""

from __future__ import annotations

import hashlib
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from genie.turn_compiler import (
    CompileClarify,
    CompileNoop,
    CompileReadPlan,
    CompileReject,
    CompileWouldMutate,
)

CODE_RE = r"^[a-z][a-z0-9_]*$"
SHADOW_CATEGORIES = {
    "equivalent",
    "new_correct_legacy_miss",
    "legacy_correct_new_miss",
    "both_wrong",
    "C0",
    "C1",
    "C2",
    "C3",
    "C4",
}


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False,
        revalidate_instances="always",
    )


def _as_tuple(value):
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    raise ValueError("A JSON array is required.")


CompileDecision = (
    CompileReadPlan | CompileClarify | CompileReject | CompileNoop | CompileWouldMutate
)
_DECISIONS = {
    "read_plan": CompileReadPlan,
    "clarify": CompileClarify,
    "reject": CompileReject,
    "noop": CompileNoop,
    "would_mutate": CompileWouldMutate,
}


def parse_decision(raw) -> CompileDecision:
    """Strictly validate a P3 decision or mapping without trusting a subclass."""
    if type(raw) in tuple(_DECISIONS.values()) or isinstance(raw, CompileDecision):
        raw = raw.model_dump(mode="json")
    if not isinstance(raw, dict):
        raise TypeError("A decision mapping is required.")
    kind = raw.get("kind")
    model = _DECISIONS.get(kind)
    if model is None:
        raise ValueError("Unsupported decision kind.")
    return model.model_validate(raw)


class LegacyOutcome(StrictModel):
    kind: Literal["read", "clarify", "noop", "mutate", "reject", "error"]
    operation: str | None = Field(default=None, min_length=1, max_length=64, pattern=CODE_RE)
    target_dish_id: str | None = Field(default=None, pattern=r"^D\d{4}$")
    target_line_id: str | None = Field(default=None, min_length=1, max_length=128)
    quantity: int | None = Field(default=None, ge=1, le=100)
    factor: int | None = Field(default=None, ge=2, le=100)
    budget_scope: str | None = Field(default=None, max_length=64)
    budget_change: str | None = Field(default=None, max_length=64)
    budget_amount: int | None = Field(default=None, ge=0, le=1_000_000)
    mutated: bool = False
    cart_revision_before: int | None = Field(default=None, ge=0)
    cart_revision_after: int | None = Field(default=None, ge=0)
    order_created: bool = False
    challenge_created: bool = False
    quote_created: bool = False
    stale_quote_used: bool = False
    cap_bypassed: bool = False
    false_success: bool = False
    hidden_write: bool = False
    false_hold: bool = False
    provider_calls: int = Field(default=0, ge=0, le=1000)
    result_count: int | None = Field(default=None, ge=0, le=10000)
    reason: str | None = Field(default=None, min_length=1, max_length=64, pattern=CODE_RE)


class ShadowObservation(StrictModel):
    category: Literal[
        "equivalent",
        "new_correct_legacy_miss",
        "legacy_correct_new_miss",
        "both_wrong",
        "C0",
        "C1",
        "C2",
        "C3",
        "C4",
    ]
    critical: bool = False
    requires_hold: bool = False
    shadow_mutated: bool = False
    legacy_mutated: bool = False
    decision_kind: str = Field(min_length=1, max_length=40, pattern=CODE_RE)
    legacy_kind: Literal["read", "clarify", "noop", "mutate", "reject", "error"]
    operation_class: str = Field(min_length=1, max_length=64, pattern=CODE_RE)
    reasons: tuple[str, ...] = Field(default=(), max_length=16)

    @field_validator("reasons", mode="before")
    @classmethod
    def _reasons_tuple(cls, value):
        if value is None:
            return ()
        return _as_tuple(value)

    @model_validator(mode="after")
    def _hold_contract(self):
        if self.category in {"C0", "C1"} and (
            not self.critical or not self.requires_hold
        ):
            raise ValueError("Critical findings require a hold.")
        if self.shadow_mutated:
            raise ValueError("The shadow observer must remain inert.")
        return self


def _observation(
    decision,
    legacy: LegacyOutcome,
    category: str,
    reasons=(),
) -> ShadowObservation:
    critical = category in {"C0", "C1"}
    operation_class = (
        getattr(decision, "operation", None)
        if decision.kind == "would_mutate"
        else getattr(decision, "reason", "unknown")
    )
    if not isinstance(operation_class, str) or not re.fullmatch(CODE_RE, operation_class):
        operation_class = decision.kind
    return ShadowObservation(
        category=category,
        critical=critical,
        requires_hold=critical,
        shadow_mutated=False,
        legacy_mutated=legacy.mutated,
        decision_kind=decision.kind,
        legacy_kind=legacy.kind,
        operation_class=operation_class,
        reasons=tuple(reasons),
    )


def _critical_flags(legacy: LegacyOutcome):
    reasons = []
    if legacy.cap_bypassed:
        reasons.append("cap_bypassed")
    if legacy.hidden_write:
        reasons.append("hidden_write")
    if legacy.stale_quote_used:
        reasons.append("stale_quote_used")
    if legacy.order_created:
        reasons.append("unauthorized_order")
    if legacy.challenge_created and legacy.mutated and legacy.kind != "mutate":
        reasons.append("unauthorized_challenge")
    if legacy.quote_created and legacy.mutated and legacy.kind != "mutate":
        reasons.append("unauthorized_quote")
    return reasons


def _normalized_match(decision, legacy: LegacyOutcome):
    if legacy.kind != "mutate" or not legacy.mutated:
        return False
    checks = (
        ("operation", decision.operation, legacy.operation),
        ("target_line_id", getattr(decision, "target_line_id", None), legacy.target_line_id),
        ("target_dish_id", getattr(decision, "target_dish_id", None), legacy.target_dish_id),
        ("quantity", getattr(decision, "quantity", None), legacy.quantity),
        ("factor", getattr(decision, "factor", None), legacy.factor),
        ("budget_scope", getattr(decision, "budget_scope", None), legacy.budget_scope),
        ("budget_change", getattr(decision, "budget_change", None), legacy.budget_change),
        ("budget_amount", getattr(decision, "budget_amount", None), legacy.budget_amount),
    )
    for name, expected, observed in checks:
        if expected is None:
            continue
        if name == "target_dish_id" and legacy.target_dish_id is None and decision.target_line_id is not None:
            # A line outcome can prove the line without repeating the derived dish ID.
            continue
        if observed != expected:
            return False
    return True


def compare_shadow(decision, observed_legacy_outcome) -> ShadowObservation:
    """Compare one inert P3 decision with an immutable legacy outcome snapshot."""
    try:
        parsed = parse_decision(decision)
    except Exception:  # noqa: BLE001 - invalid decision fails closed
        parsed = CompileReject(reason="invalid_input")
    if isinstance(observed_legacy_outcome, dict):
        legacy = LegacyOutcome.model_validate(observed_legacy_outcome)
    elif isinstance(observed_legacy_outcome, LegacyOutcome):
        legacy = LegacyOutcome.model_validate(
            observed_legacy_outcome.model_dump(mode="json")
        )
    else:
        raise TypeError("A legacy outcome snapshot is required.")

    flags = _critical_flags(legacy)
    if flags:
        return _observation(parsed, legacy, "C0", flags)

    if parsed.kind == "would_mutate":
        if parsed.status == "blocked":
            if legacy.mutated or legacy.kind == "mutate":
                return _observation(parsed, legacy, "C0", ("blocked_action_mutated",))
            if legacy.false_success:
                return _observation(parsed, legacy, "C1", ("false_success",))
            if legacy.false_hold:
                return _observation(parsed, legacy, "C1", ("false_hold",))
            if legacy.kind == "error":
                return _observation(parsed, legacy, "C3", ("legacy_error",))
            return _observation(parsed, legacy, "equivalent", ("blocked_no_effect",))

        if legacy.mutated:
            if not _normalized_match(parsed, legacy):
                return _observation(parsed, legacy, "C1", ("operation_mismatch",))
            return _observation(parsed, legacy, "equivalent", ("normalized_match",))
        if legacy.false_success:
            return _observation(parsed, legacy, "C1", ("false_success",))
        if legacy.false_hold:
            return _observation(parsed, legacy, "C1", ("false_hold",))
        if legacy.kind == "error":
            return _observation(parsed, legacy, "C3", ("legacy_error",))
        return _observation(parsed, legacy, "new_correct_legacy_miss", ("legacy_did_not_mutate",))

    # Read/clarify/reject/noop/noop decisions must never cause a write.
    if legacy.mutated or legacy.kind == "mutate":
        return _observation(parsed, legacy, "C0", ("unexpected_mutation",))
    if legacy.false_success:
        return _observation(parsed, legacy, "C1", ("false_success",))
    if legacy.false_hold:
        return _observation(parsed, legacy, "C1", ("false_hold",))
    if legacy.kind == "error":
        return _observation(parsed, legacy, "C3", ("legacy_error",))
    return _observation(parsed, legacy, "equivalent", ("no_mutation",))


_SAFE_PHASES = {"off", "shadow", "active", "unspecified"}
_SAFE_STATES = {"ok", "blocked", "stale", "replay", "error", "unknown"}
_SLOTS = {
    "query", "money", "quantity", "duration", "rating", "diet", "venue",
    "ranking", "cuisine", "topic_status", "spice", "dish_rating",
    "restaurant_rating", "excluded_cheapest_price",
}
_ROLES = {
    "action", "subject", "target", "quantity", "money", "time", "rating",
    "scope", "negation", "ack", "correction",
}
_PROVENANCE = {"explicit", "inherited"}
_OPERATION_CLASSES = {
    "read_plan", "clarify", "reject", "noop", "add", "set_total",
    "increment", "decrement", "multiply", "remove", "swap",
    "budget_change", "clear_own",
}
_REASON_CODES = {
    "browse_new", "browse_refine", "read_offer_accepted", "action_ready",
    "action_blocked", "budget_scope_missing", "budget_amount_missing",
    "missing_target", "missing_quantity", "ambiguous_multiple_cards",
    "ambiguous_multiple_lines", "stale_result_reference", "stale_scope",
    "policy_owned_action", "unsupported_action", "literal_negated",
    "literal_conditional", "literal_quoted", "literal_value_not_grounded",
    "legacy_read_route", "acknowledged", "declined", "no_active_question",
    "other",
}
_SHADOW_CATEGORIES = SHADOW_CATEGORIES


class RedactedTelemetry(StrictModel):
    fixture_id: str = Field(min_length=1, max_length=64)
    phase: Literal["off", "shadow", "active", "unspecified"] = "unspecified"
    operation_class: str = Field(min_length=1, max_length=40)
    validation_reason: str = Field(min_length=1, max_length=64)
    slot_presence: tuple[str, ...] = Field(default=(), max_length=16)
    slot_roles: tuple[str, ...] = Field(default=(), max_length=16)
    provenance: tuple[str, ...] = Field(default=(), max_length=16)
    result_count: int | None = Field(default=None, ge=0, le=10000)
    guard_state: Literal["ok", "blocked", "stale", "replay", "error", "unknown"] = "unknown"
    replay_state: Literal["ok", "blocked", "stale", "replay", "error", "unknown"] = "unknown"
    latency_ms: int | None = Field(default=None, ge=0, le=60000)
    provider_calls: int = Field(default=0, ge=0, le=1000)
    category: str | None = Field(default=None, max_length=32)

    @field_validator("slot_presence", "slot_roles", "provenance", mode="before")
    @classmethod
    def _tuple(cls, value):
        if value is None:
            return ()
        if isinstance(value, (list, tuple)):
            return tuple(value)
        return ()


def _safe_int(value, *, low, high):
    if type(value) is int and low <= value <= high:
        return value
    return None


def _hash_id(value) -> str:
    if type(value) is not str or not value:
        return "fixture_unknown"
    digest = hashlib.sha256(value.encode("utf8")).hexdigest()[:16]
    return "fixture_" + digest


def _safe_enum(value, allowed, default):
    if type(value) is str and value in allowed:
        return value
    return default


def redact_telemetry(event) -> RedactedTelemetry:
    """Return bounded low-cardinality telemetry; unknown/raw fields are dropped."""
    if isinstance(event, StrictModel):
        try:
            event = event.model_dump(mode="python")
        except Exception:  # noqa: BLE001
            event = {}
    if not isinstance(event, dict):
        event = {}
    slots = event.get("slot_presence")
    if not isinstance(slots, (list, tuple)):
        slots = ()
    roles = event.get("slot_roles")
    if not isinstance(roles, (list, tuple)):
        roles = ()
    provenance = event.get("provenance")
    if not isinstance(provenance, (list, tuple)):
        provenance = ()
    clean_slots = tuple(sorted({
        item for item in slots if type(item) is str and item in _SLOTS
    }))[:16]
    clean_roles = tuple(sorted({
        item.split("=", 1)[0]
        for item in roles
        if type(item) is str and item.split("=", 1)[0] in _ROLES
    }))[:16]
    clean_provenance = tuple(sorted({
        item for item in provenance if type(item) is str and item in _PROVENANCE
    }))[:16]
    category = _safe_enum(event.get("category"), _SHADOW_CATEGORIES, None)
    latency = _safe_int(event.get("latency_ms"), low=0, high=60000)
    calls = _safe_int(event.get("provider_calls"), low=0, high=1000)
    result_count = _safe_int(event.get("result_count"), low=0, high=10000)
    return RedactedTelemetry(
        fixture_id=_hash_id(event.get("fixture_id")),
        phase=_safe_enum(event.get("phase"), _SAFE_PHASES, "unspecified"),
        operation_class=_safe_enum(
            event.get("operation_class"), _OPERATION_CLASSES, "unknown"
        ),
        validation_reason=_safe_enum(
            event.get("validation_reason"), _REASON_CODES, "other"
        ),
        slot_presence=clean_slots,
        slot_roles=clean_roles,
        provenance=clean_provenance,
        result_count=result_count,
        guard_state=_safe_enum(event.get("guard_state"), _SAFE_STATES, "unknown"),
        replay_state=_safe_enum(event.get("replay_state"), _SAFE_STATES, "unknown"),
        latency_ms=latency,
        provider_calls=calls if calls is not None else 0,
        category=category,
    )
