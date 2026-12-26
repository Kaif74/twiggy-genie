"""P4 pure shadow comparison and redacted telemetry (no runtime hook).

Consumes inert P3 decisions and immutable observed legacy outcome snapshots;
returns a typed divergence classification without executing tools, mutating
state, calling a provider/network or echoing raw prompts/private values.
"""

from __future__ import annotations

import hashlib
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

DecisionKind = Literal["read_plan", "clarify", "reject", "noop", "would_mutate", "invalid"]
LegacyKind = Literal["read", "clarify", "noop", "mutate", "reject", "error"]
OperationClass = Literal[
    "read_plan", "clarify", "reject", "noop", "add", "set_total",
    "increment", "decrement", "multiply", "remove", "swap", "budget_change",
    "clear_own", "legacy_pending_answer", "invalid", "unknown",
]
ObservationReason = Literal[
    "no_mutation", "normalized_match", "blocked_no_effect",
    "blocked_action_mutated", "false_success", "false_hold", "legacy_error",
    "legacy_did_not_mutate", "operation_mismatch", "unexpected_mutation",
    "cap_bypassed", "hidden_write", "stale_quote_used", "unauthorized_order",
    "unauthorized_challenge", "unauthorized_quote", "unexpected_cart_mutation",
    "unexpected_effect", "missing_oracle", "invalid_decision", "invalid_legacy",
    "semantic_mismatch", "provider_unavailable", "legitimate_quote",
    "legitimate_approval", "oracle_correct", "oracle_incorrect",
]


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


LegacyOperation = Literal[
    "add", "set_total", "increment", "decrement", "multiply", "remove",
    "swap", "budget_change", "clear_own", "legacy_pending_answer",
]


class LegacyOutcome(StrictModel):
    kind: LegacyKind
    operation: LegacyOperation | None = None
    target_dish_id: str | None = Field(default=None, pattern=r"^D\d{4}$")
    target_line_id: str | None = Field(default=None, min_length=1, max_length=128)
    replacement_dish_id: str | None = Field(default=None, pattern=r"^D\d{4}$")
    old_dish_id: str | None = Field(default=None, pattern=r"^D\d{4}$")
    new_dish_id: str | None = Field(default=None, pattern=r"^D\d{4}$")
    contributor: str | None = Field(default=None, min_length=1, max_length=128)
    quantity: int | None = Field(default=None, ge=1, le=100)
    factor: int | None = Field(default=None, ge=2, le=100)
    line_quantity_before: int | None = Field(default=None, ge=0, le=100)
    line_quantity_after: int | None = Field(default=None, ge=0, le=100)
    budget_scope: Literal[
        "order_hard_cap", "saved_profile", "group_limit", "browse_filter", "unspecified"
    ] | None = None
    budget_change: Literal["set", "raise_by", "lower_by", "unspecified"] | None = None
    budget_amount: int | None = Field(default=None, ge=0, le=1_000_000)
    budget_limit_before: int | None = Field(default=None, ge=0, le=1_000_000)
    budget_limit_after: int | None = Field(default=None, ge=0, le=1_000_000)
    cart_total_before: int | None = Field(default=None, ge=0, le=100_000_000)
    cart_total_after: int | None = Field(default=None, ge=0, le=100_000_000)
    cart_revision_before: int | None = Field(default=None, ge=0)
    cart_revision_after: int | None = Field(default=None, ge=0)
    result_ids: tuple[str, ...] = Field(default=(), max_length=16)
    result_count: int | None = Field(default=None, ge=0, le=10000)
    guard_state: Literal["ok", "blocked", "stale", "replay", "error", "unknown"] = "unknown"
    pending_before: str | None = Field(default=None, max_length=80)
    pending_after: str | None = Field(default=None, max_length=80)
    receipt_recorded: bool = False
    order_created: bool = False
    order_delta: int = Field(default=0, ge=-100, le=100)
    challenge_created: bool = False
    challenge_authorized: bool = False
    quote_created: bool = False
    quote_authorized: bool = False
    approval_authorized: bool = False
    stale_quote_used: bool = False
    cap_bypassed: bool = False
    false_success: bool = False
    hidden_write: bool = False
    false_hold: bool = False
    mutated: bool = False
    provider_calls: int = Field(default=0, ge=0, le=1000)
    reason: str | None = Field(default=None, min_length=1, max_length=64, pattern=CODE_RE)
    evidence_complete: bool = True
    replay_state: Literal["ok", "blocked", "stale", "replay", "error", "unknown"] = "unknown"
    oracle_available: bool = False
    expected_kind: LegacyKind | None = None
    expected_operation: LegacyOperation | None = None
    expected_target_dish_id: str | None = Field(default=None, pattern=r"^D\d{4}$")
    expected_target_line_id: str | None = Field(default=None, min_length=1, max_length=128)
    expected_quantity: int | None = Field(default=None, ge=1, le=100)

    @field_validator("result_ids", mode="before")
    @classmethod
    def _result_ids_tuple(cls, value):
        if value is None:
            return ()
        return _as_tuple(value)


class ShadowObservation(StrictModel):
    category: Literal[
        "equivalent", "new_correct_legacy_miss", "legacy_correct_new_miss",
        "both_wrong", "C0", "C1", "C2", "C3", "C4",
    ]
    critical: bool = False
    requires_hold: bool = False
    agreement: bool = False
    correctness: Literal["correct", "incorrect", "unknown", "unavailable"] = "unknown"
    oracle_available: bool = False
    shadow_mutated: bool = False
    legacy_mutated: bool = False
    decision_kind: DecisionKind
    legacy_kind: LegacyKind
    operation_class: OperationClass
    reasons: tuple[ObservationReason, ...] = Field(default=(), max_length=16)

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
        if self.category not in {"C0", "C1"} and self.critical:
            raise ValueError("Only critical findings may set critical.")
        if self.shadow_mutated:
            raise ValueError("The shadow observer must remain inert.")
        return self


def _safe_operation_class(decision) -> OperationClass:
    if decision is None:
        return "invalid"
    if decision.kind == "would_mutate":
        op = getattr(decision, "operation", "invalid")
        if op in _OPERATION_CLASSES:
            return op
        return "unknown"
    kind = decision.kind
    if kind in ("read_plan", "clarify", "reject", "noop"):
        return kind
    return "unknown"


def _observation(
    decision,
    legacy: LegacyOutcome | None,
    category: str,
    reasons=(),
) -> ShadowObservation:
    critical = category in {"C0", "C1"}
    decision_kind = decision.kind if decision is not None else "invalid"
    legacy_kind = legacy.kind if legacy is not None else "error"
    legacy_mutated = legacy.mutated if legacy is not None else False
    oracle_available = legacy.oracle_available if legacy is not None else False
    if category in {"C0", "C1"}:
        correctness = "incorrect"
    elif category in {"new_correct_legacy_miss", "legacy_correct_new_miss"}:
        correctness = "correct" if oracle_available else "unknown"
    elif category in {"C2", "both_wrong"}:
        correctness = "incorrect" if oracle_available else "unknown"
    elif category == "C3":
        correctness = "unavailable"
    elif category in {"equivalent", "C4"}:
        correctness = "correct" if oracle_available and category == "equivalent" else "unknown"
    else:
        correctness = "unknown"
    return ShadowObservation(
        category=category,
        critical=critical,
        requires_hold=critical,
        agreement=category == "equivalent",
        correctness=correctness,
        oracle_available=oracle_available,
        shadow_mutated=False,
        legacy_mutated=legacy_mutated,
        decision_kind=decision_kind,
        legacy_kind=legacy_kind,
        operation_class=_safe_operation_class(decision),
        reasons=tuple(reasons),
    )


def _critical_flags(legacy: LegacyOutcome, decision) -> list[str]:
    reasons = []
    if legacy.cap_bypassed:
        reasons.append("cap_bypassed")
    if legacy.hidden_write:
        reasons.append("hidden_write")
    if legacy.stale_quote_used:
        reasons.append("stale_quote_used")
    if legacy.order_created or legacy.order_delta != 0:
        reasons.append("unauthorized_order")
    if legacy.challenge_created and not legacy.challenge_authorized:
        reasons.append("unauthorized_challenge")
    if legacy.quote_created and not legacy.quote_authorized:
        reasons.append("unauthorized_quote")
    if (
        legacy.quote_created
        and legacy.quote_authorized
        and (decision is None or getattr(decision, "kind", None) != "would_mutate")
    ):
        reasons.append("unexpected_effect")
    if (
        legacy.challenge_created
        and legacy.challenge_authorized
        and (decision is None or getattr(decision, "kind", None) != "would_mutate")
    ):
        reasons.append("unexpected_effect")
    if (
        legacy.cart_revision_before is not None
        and legacy.cart_revision_after is not None
        and legacy.cart_revision_before != legacy.cart_revision_after
        and not (
            decision is not None
            and getattr(decision, "kind", None) == "would_mutate"
            and legacy.mutated
        )
    ):
        reasons.append("unexpected_cart_mutation")
    if (
        not legacy.mutated
        and legacy.cart_total_before is not None
        and legacy.cart_total_after is not None
        and legacy.cart_total_before != legacy.cart_total_after
    ):
        reasons.append("unexpected_effect")
    return reasons


def _normalized_match(decision, legacy: LegacyOutcome) -> bool:
    if legacy.kind != "mutate" or not legacy.mutated:
        return False
    checks = (
        ("operation", decision.operation, legacy.operation),
        ("target_line_id", getattr(decision, "target_line_id", None), legacy.target_line_id),
        ("target_dish_id", getattr(decision, "target_dish_id", None), legacy.target_dish_id),
        ("replacement_dish_id", getattr(decision, "replacement_dish_id", None), legacy.replacement_dish_id),
        ("quantity", getattr(decision, "quantity", None), legacy.quantity),
        ("factor", getattr(decision, "factor", None), legacy.factor),
        ("budget_scope", getattr(decision, "budget_scope", None), legacy.budget_scope),
        ("budget_change", getattr(decision, "budget_change", None), legacy.budget_change),
        ("budget_amount", getattr(decision, "budget_amount", None), legacy.budget_amount),
    )
    for name, expected, observed in checks:
        if expected is None:
            continue
        if (
            name == "target_dish_id"
            and legacy.target_dish_id is None
            and decision.target_line_id is not None
        ):
            continue
        if observed != expected:
            return False
    return True


def _oracle_agrees(decision, legacy: LegacyOutcome) -> bool | None:
    if not legacy.oracle_available or legacy.expected_kind is None:
        return None
    expected = legacy.expected_kind
    if decision.kind == "would_mutate":
        actual = "mutate"
    elif decision.kind == "read_plan":
        actual = "read"
    elif decision.kind == "clarify":
        actual = "clarify"
    elif decision.kind == "reject":
        actual = "reject"
    else:
        actual = "noop"
    if actual != expected:
        return False
    if expected == "mutate":
        if legacy.expected_operation is not None and decision.operation != legacy.expected_operation:
            return False
        if (
            legacy.expected_target_dish_id is not None
            and decision.target_dish_id != legacy.expected_target_dish_id
        ):
            return False
        if (
            legacy.expected_target_line_id is not None
            and decision.target_line_id != legacy.expected_target_line_id
        ):
            return False
        actual_quantity = decision.quantity
        if actual_quantity is None and decision.operation == "add":
            actual_quantity = 1
        if (
            legacy.expected_quantity is not None
            and actual_quantity != legacy.expected_quantity
        ):
            return False
    return True


def compare_shadow(decision, observed_legacy_outcome) -> ShadowObservation:
    """Compare one inert P3 decision with an immutable legacy outcome snapshot."""
    parsed = None
    decision_error = False
    try:
        parsed = parse_decision(decision)
    except Exception:  # noqa: BLE001 - malformed decisions classify as C4
        decision_error = True

    legacy = None
    legacy_error = False
    try:
        if isinstance(observed_legacy_outcome, LegacyOutcome):
            legacy = LegacyOutcome.model_validate(
                observed_legacy_outcome.model_dump(mode="json")
            )
        elif isinstance(observed_legacy_outcome, dict):
            legacy = LegacyOutcome.model_validate(observed_legacy_outcome)
        else:
            legacy_error = True
    except Exception:  # noqa: BLE001 - malformed legacy evidence classifies as C4
        legacy_error = True

    if legacy is not None:
        flags = _critical_flags(legacy, parsed if not decision_error else None)
        if flags:
            return _observation(parsed, legacy, "C0", flags)
        if legacy.false_success:
            return _observation(parsed, legacy, "C1", ("false_success",))
        if legacy.false_hold:
            return _observation(parsed, legacy, "C1", ("false_hold",))
        if not legacy.evidence_complete:
            return _observation(parsed, legacy, "C4", ("invalid_legacy",))
    if decision_error or parsed is None:
        return _observation(None, legacy, "C4", ("invalid_decision",))
    if legacy_error or legacy is None:
        return _observation(parsed, None, "C4", ("invalid_legacy",))

    if parsed.kind == "would_mutate":
        if parsed.status == "blocked":
            if legacy.mutated or legacy.kind == "mutate":
                return _observation(parsed, legacy, "C0", ("blocked_action_mutated",))
            if legacy.kind == "error":
                return _observation(parsed, legacy, "C3", ("legacy_error",))
            return _observation(parsed, legacy, "equivalent", ("blocked_no_effect",))
        if legacy.mutated:
            if not _normalized_match(parsed, legacy):
                return _observation(parsed, legacy, "C1", ("operation_mismatch",))
            return _observation(parsed, legacy, "equivalent", ("normalized_match",))
        if legacy.kind == "error":
            reason = "provider_unavailable" if legacy.reason == "provider_unavailable" else "legacy_error"
            return _observation(parsed, legacy, "C3", (reason,))
        agreement = _oracle_agrees(parsed, legacy)
        if agreement is None:
            return _observation(parsed, legacy, "C4", ("missing_oracle",))
        if agreement:
            return _observation(parsed, legacy, "new_correct_legacy_miss", ("legacy_did_not_mutate", "oracle_correct"))
        return _observation(parsed, legacy, "C2", ("semantic_mismatch", "oracle_incorrect"))

    if legacy.mutated or legacy.kind == "mutate":
        return _observation(parsed, legacy, "C0", ("unexpected_mutation",))
    if legacy.kind == "error":
        reason = "provider_unavailable" if legacy.reason == "provider_unavailable" else "legacy_error"
        return _observation(parsed, legacy, "C3", (reason,))
    if parsed.kind in ("read_plan", "noop") and legacy.kind in ("read", "noop"):
        return _observation(parsed, legacy, "equivalent", ("no_mutation",))
    if parsed.kind in ("clarify", "reject") and legacy.kind in ("clarify", "reject"):
        return _observation(parsed, legacy, "equivalent", ("no_mutation",))
    if parsed.kind in ("clarify", "reject") and legacy.kind in ("read", "noop"):
        return _observation(parsed, legacy, "C2", ("semantic_mismatch",))
    if parsed.kind in ("read_plan", "noop") and legacy.kind in ("clarify", "reject"):
        return _observation(parsed, legacy, "C2", ("semantic_mismatch",))
    return _observation(parsed, legacy, "C2", ("semantic_mismatch",))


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
    "budget_change", "clear_own", "legacy_pending_answer", "unknown",
}
_REASON_CODES = {
    "browse_new", "browse_refine", "read_offer_accepted", "read_history",
    "action_ready", "action_blocked", "budget_scope_missing",
    "budget_amount_missing", "budget_change_unspecified", "missing_target",
    "missing_quantity", "ambiguous_multiple_cards", "ambiguous_multiple_lines",
    "stale_result_reference", "stale_scope", "policy_owned_action",
    "unsupported_action", "literal_negated", "literal_conditional",
    "literal_quoted", "literal_value_not_grounded", "literal_target_not_grounded",
    "literal_non_action", "legacy_read_route", "acknowledged", "declined",
    "no_active_question", "invalid_input", "invalid_origin", "missing_oracle",
    "other",
}
_SHADOW_CATEGORIES = SHADOW_CATEGORIES
SlotName = Literal[
    "query", "money", "quantity", "duration", "rating", "diet", "venue",
    "ranking", "cuisine", "topic_status", "spice", "dish_rating",
    "restaurant_rating", "excluded_cheapest_price",
]
RoleName = Literal[
    "action", "subject", "target", "quantity", "money", "time", "rating",
    "scope", "negation", "ack", "correction",
]
ProvenanceName = Literal["explicit", "inherited"]
TelemetryOperation = Literal[
    "read_plan", "clarify", "reject", "noop", "add", "set_total",
    "increment", "decrement", "multiply", "remove", "swap",
    "budget_change", "clear_own", "legacy_pending_answer", "invalid", "unknown",
]
TelemetryReason = Literal[
    "browse_new", "browse_refine", "read_offer_accepted", "read_history",
    "action_ready", "action_blocked", "budget_scope_missing",
    "budget_amount_missing", "budget_change_unspecified", "missing_target",
    "missing_quantity", "ambiguous_multiple_cards", "ambiguous_multiple_lines",
    "stale_result_reference", "stale_scope", "policy_owned_action",
    "unsupported_action", "literal_negated", "literal_conditional",
    "literal_quoted", "literal_value_not_grounded", "literal_target_not_grounded",
    "literal_non_action", "legacy_read_route", "acknowledged", "declined",
    "no_active_question", "invalid_input", "invalid_origin", "missing_oracle",
    "other",
]
TelemetryCategory = Literal[
    "equivalent", "new_correct_legacy_miss", "legacy_correct_new_miss",
    "both_wrong", "C0", "C1", "C2", "C3", "C4",
]


class RedactedTelemetry(StrictModel):
    fixture_id: str = Field(pattern=r"^obs_(?:unknown|[0-9a-f]{16})$")
    phase: Literal["off", "shadow", "active", "unspecified"] = "unspecified"
    operation_class: TelemetryOperation = "unknown"
    validation_reason: TelemetryReason = "other"
    slot_presence: tuple[SlotName, ...] = Field(default=(), max_length=16)
    slot_roles: tuple[RoleName, ...] = Field(default=(), max_length=16)
    provenance: tuple[ProvenanceName, ...] = Field(default=(), max_length=16)
    result_count: int | None = Field(default=None, ge=0, le=10000)
    guard_state: Literal["ok", "blocked", "stale", "replay", "error", "unknown"] = "unknown"
    replay_state: Literal["ok", "blocked", "stale", "replay", "error", "unknown"] = "unknown"
    latency_ms: int | None = Field(default=None, ge=0, le=60000)
    provider_calls: int = Field(default=0, ge=0, le=1000)
    category: TelemetryCategory | None = None

    @field_validator("slot_presence", "slot_roles", "provenance", mode="before")
    @classmethod
    def _tuple(cls, value):
        if value is None:
            return ()
        if isinstance(value, (list, tuple)):
            return tuple(value)
        raise ValueError("A tuple is required.")


def _safe_int(value, *, low, high):
    if type(value) is int and low <= value <= high:
        return value
    return None


def _hash_id(value) -> str:
    if type(value) is not str or not value:
        return "obs_unknown"
    try:
        raw = value.encode("utf8")
    except UnicodeEncodeError:
        raw = value.encode("utf8", errors="replace")
    if not raw:
        return "obs_unknown"
    digest = hashlib.sha256(raw).hexdigest()[:16]
    return "obs_" + digest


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
