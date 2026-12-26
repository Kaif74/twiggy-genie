"""P4 pure shadow comparison and redacted telemetry (no runtime hook).

Consumes inert P3 decisions and immutable observed legacy outcome snapshots;
returns a typed divergence classification without executing tools, mutating
state, calling a provider/network or echoing raw prompts/private values.
"""

from __future__ import annotations

import hashlib
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from genie.turn_compiler import (
    CompileClarify,
    CompileNoop,
    CompileReadPlan,
    CompileReject,
    CompileWouldMutate,
)
from genie.turn_context import BrowseState, bounded_plain, validate_internal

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
    "missing_effect_evidence", "contradictory_effect", "read_constraint_mismatch",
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
    if isinstance(raw, CompileDecision):
        raw = bounded_plain(raw)
    if type(raw) is not dict:
        raise TypeError("A decision mapping is required.")
    raw = bounded_plain(raw)
    kind = raw.get("kind")
    model = _DECISIONS.get(kind) if type(kind) is str else None
    if model is None:
        raise ValueError("Unsupported decision kind.")
    return validate_internal(model, raw)


DishId = Annotated[str, Field(pattern=r"^D[0-9]{4}$")]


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
    result_ids: tuple[DishId, ...] = Field(default=(), max_length=16)
    result_count: int | None = Field(default=None, ge=0, le=10000)
    read_browse: BrowseState | None = None
    read_purpose: Literal["browse", "additional"] | None = None
    read_limit: int | None = Field(default=None, ge=0, le=1_000_000)
    read_available: int | None = Field(default=None, ge=0, le=1_000_000)
    read_browse_spend: int | None = Field(default=None, ge=0, le=1_000_000)
    read_quantity: int | None = Field(default=None, ge=1, le=100)
    read_allow_other_dish: bool | None = None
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
    expected_kind: Literal["read", "clarify", "noop", "mutate", "reject", "error", "blocked"] | None = None
    expected_operation: LegacyOperation | None = None
    expected_target_dish_id: str | None = Field(default=None, pattern=r"^D\d{4}$")
    expected_target_line_id: str | None = Field(default=None, min_length=1, max_length=128)
    expected_quantity: int | None = Field(default=None, ge=1, le=100)
    expected_replacement_dish_id: str | None = Field(default=None, pattern=r"^D\d{4}$")
    expected_resulting_quantity: int | None = Field(default=None, ge=0, le=1000)
    expected_cart_total: int | None = Field(default=None, ge=0, le=100_000_000)
    expected_budget_limit: int | None = Field(default=None, ge=0, le=1_000_000)
    expected_budget_scope: Literal[
        "order_hard_cap", "saved_profile", "group_limit", "browse_filter", "unspecified"
    ] | None = None
    expected_browse: BrowseState | None = None
    expected_result_ids: tuple[DishId, ...] | None = Field(default=None, max_length=16)

    @field_validator("result_ids", "expected_result_ids", mode="before")
    @classmethod
    def _result_ids_tuple(cls, value):
        if value is None:
            return None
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
        if self.category == "C4" and not self.requires_hold:
            raise ValueError("Insufficient evidence cannot clear a release hold.")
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
    elif category == "new_correct_legacy_miss":
        correctness = "correct" if oracle_available else "unknown"
    elif category == "legacy_correct_new_miss" or category in {"C2", "both_wrong"}:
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
        requires_hold=critical or category == "C4",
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


def _changed(before, after) -> bool:
    return before is not None and after is not None and before != after


def _critical_flags(legacy: LegacyOutcome, decision, *, synthetic_classifier=False) -> list[str]:
    reasons = []
    hypothetical = (
        decision is not None
        and decision.kind == "would_mutate"
        and decision.status == "hypothetical"
    )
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
    # Missing/invalid proposals or incomplete effect measurements cannot
    # condemn a legitimate legacy-only operation. Explicit unauthorized or
    # contradictory effects above/below remain holds even without a proposal.
    independently_authorized = (
        decision is not None and legacy.oracle_available
        and legacy.expected_kind == "mutate"
        and _oracle_agrees(decision, legacy, synthetic_classifier=synthetic_classifier)[1] is True
        and (synthetic_classifier or _actual_mutation_proof(decision, legacy) is True)
    )
    proven_no_authority = (
        legacy.evidence_complete and decision is not None and not hypothetical
        and not independently_authorized
    )
    if (legacy.quote_created or legacy.challenge_created) and proven_no_authority:
        reasons.append("unexpected_effect")
    if _changed(legacy.cart_revision_before, legacy.cart_revision_after) and (
        proven_no_authority or not legacy.mutated
    ):
        reasons.append("unexpected_cart_mutation")
    state_delta = any(
        _changed(before, after) for before, after in (
            (legacy.cart_total_before, legacy.cart_total_after),
            (legacy.line_quantity_before, legacy.line_quantity_after),
            (legacy.budget_limit_before, legacy.budget_limit_after),
            (legacy.old_dish_id, legacy.new_dish_id),
        )
    )
    if state_delta and (proven_no_authority or not legacy.mutated):
        reasons.append("unexpected_effect")
    return list(dict.fromkeys(reasons))


def _browse_key(browse: BrowseState):
    """Semantic read constraints, excluding result decorations/provenance.

    The existing legacy BrowseTask stores inclusive integer INR bounds.
    Normalize strict integer bounds once, on both observed and proposed
    representations. Preserve every other user-visible filter.
    """
    data = browse.model_dump(mode="json")
    for key in ("lowest_total", "venues", "provenance"):
        data.pop(key, None)
    money = data.get("money")
    if money:
        low, high = money.get("minimum"), money.get("maximum")
        if low is not None and not money.get("minimum_inclusive", True):
            low += 1
        if high is not None and not money.get("maximum_inclusive", True):
            high -= 1
        data["money"] = {"minimum": low, "maximum": high, "scope": money.get("scope")}
        if money.get("scope") == "total":
            if data.get("spend") not in (None, money.get("maximum"), high):
                raise ValueError("Conflicting read price caps.")
            data["spend"] = high
    mins = data.get("minutes")
    maximum = data.get("maximum_minutes")
    if mins is not None and maximum is not None and mins != maximum:
        raise ValueError("Conflicting delivery bounds.")
    data["minutes"] = maximum if maximum is not None else mins
    data.pop("maximum_minutes", None)
    if data.get("ranking_mode") == "default":
        data["ranking_mode"] = None
    return data


def _compare_pairs(pairs) -> bool | None:
    """False: proven mismatch; None: missing proof; True: complete match."""
    missing = False
    for expected, observed in pairs:
        if expected is None:
            continue
        if observed is None:
            missing = True
        elif observed != expected:
            return False
    return None if missing else True


def _normalized_match(decision, legacy: LegacyOutcome) -> bool | None:
    if legacy.kind != "mutate" or not legacy.mutated:
        return False
    actual_target = legacy.target_dish_id or legacy.old_dish_id
    if (legacy.target_dish_id is not None and legacy.old_dish_id is not None
        and legacy.target_dish_id != legacy.old_dish_id):
        return False
    actual_replacement = legacy.replacement_dish_id or legacy.new_dish_id
    if (
        legacy.replacement_dish_id is not None and legacy.new_dish_id is not None
        and legacy.replacement_dish_id != legacy.new_dish_id
    ):
        return False
    relative_set = (
        decision.operation in ("increment", "decrement", "multiply")
        and legacy.operation == "set_total"
    )
    arithmetic_proof = True
    if relative_set:
        before, after = legacy.line_quantity_before, legacy.line_quantity_after
        delta = decision.factor if decision.operation == "multiply" else decision.quantity
        if before is None or after is None or delta is None or decision.resulting_quantity is None:
            arithmetic_proof = None
        else:
            expected_after = {
                "increment": before + delta,
                "decrement": before - delta,
                "multiply": before * delta,
            }[decision.operation]
            arithmetic_proof = (
                expected_after == after == decision.resulting_quantity
                and legacy.quantity == after
            )
        if arithmetic_proof is False:
            return False
    result = _compare_pairs((
        (None if relative_set else decision.operation, legacy.operation),
        (decision.target_line_id, legacy.target_line_id),
        (decision.target_dish_id, actual_target),
        (decision.replacement_dish_id, actual_replacement),
        (None if relative_set else decision.quantity, legacy.quantity),
        (None if relative_set else decision.factor, legacy.factor),
        (decision.budget_scope, legacy.budget_scope),
        (decision.budget_change, legacy.budget_change),
        (decision.budget_amount, legacy.budget_amount),
        (decision.resulting_quantity, legacy.line_quantity_after),
        (decision.new_total, legacy.cart_total_after),
        (decision.resulting_budget_limit, legacy.budget_limit_after),
        (decision.origin_cart_revision, legacy.cart_revision_before),
    ))
    if (
        legacy.cart_revision_before is not None and legacy.cart_revision_after is not None
        and legacy.cart_revision_after != legacy.cart_revision_before + 1
    ):
        return False
    if decision.origin_cart_revision is not None and legacy.cart_revision_after is None:
        return False if result is False else None
    if arithmetic_proof is None and result is not False:
        return None
    return result


def _actual_mutation_proof(decision, legacy: LegacyOutcome) -> bool | None:
    """Actual persisted receipt/revision and operation-specific arithmetic.

    No origin-result revision fallback: fresh literal operations have no
    result set but still have a canonical admitted OperationOrigin.
    """
    before = legacy.cart_revision_before
    after = legacy.cart_revision_after
    old_total = legacy.cart_total_before
    new_total = legacy.cart_total_after
    if not legacy.receipt_recorded or None in (before, after, old_total, new_total):
        return None
    if after != before + 1:
        return False
    if isinstance(decision, CompileWouldMutate) and decision.status == "hypothetical":
        if decision.origin is None:
            return None
        if before != decision.origin.cart_revision:
            return False
    op = legacy.operation
    if op == "budget_change":
        if legacy.budget_scope is None or legacy.budget_change is None or (
            legacy.budget_amount is None or legacy.budget_limit_after is None
        ):
            return None
        if old_total != new_total:
            return False
        amount = legacy.budget_amount
        if legacy.budget_change == "set":
            return legacy.budget_limit_after == amount
        if legacy.budget_limit_before is None:
            return None
        if legacy.budget_change in ("raise_by", "lower_by"):
            difference = amount if legacy.budget_change == "raise_by" else -amount
            return legacy.budget_limit_after == legacy.budget_limit_before + difference
        return None
    if op == "clear_own":
        # A whole-cart operation needs a complete owned-line delta; the
        # current single-line ledger cannot prove its full scope.
        return None
    q0, q1 = legacy.line_quantity_before, legacy.line_quantity_after
    if q0 is None or q1 is None or (
        legacy.target_dish_id is None and legacy.old_dish_id is None
    ):
        return None
    if op in ("add", "set_total", "increment", "decrement"):
        if legacy.quantity is None:
            return None
        q = legacy.quantity
        goal = {"add": q0 + q, "set_total": q, "increment": q0 + q, "decrement": q0 - q}[op]
        if goal != q1:
            return False
        if (q1 > q0 and new_total < old_total) or (q1 < q0 and new_total > old_total):
            return False
        return not (q1 == q0 and new_total != old_total)
    if op == "multiply":
        if legacy.factor is None:
            return None
        return q1 == q0 * legacy.factor and new_total >= old_total
    if op == "remove":
        return q0 > 0 and q1 == 0 and new_total <= old_total
    if op == "swap":
        if legacy.replacement_dish_id is None and legacy.new_dish_id is None:
            return None
        return q0 > 0 and q1 > 0
    return None


def _complete_mutation_oracle(legacy: LegacyOutcome) -> bool:
    """Independent gold must specify the exact operation and material effect."""
    op = legacy.expected_operation
    if op is None or legacy.expected_cart_total is None:
        return False
    if op == "budget_change":
        return legacy.expected_budget_scope is not None and legacy.expected_budget_limit is not None
    if op == "clear_own":
        return False  # current single-line oracle cannot prove full clear
    if legacy.expected_target_dish_id is None or legacy.expected_resulting_quantity is None:
        return False
    if op == "swap" and legacy.expected_replacement_dish_id is None:
        return False
    if op in ("add", "set_total", "increment", "decrement", "multiply", "swap"):
        return legacy.expected_quantity is not None
    return op == "remove"


def _read_match(decision, legacy: LegacyOutcome) -> bool | None:
    if legacy.kind != "read":
        return False
    pairs = (
        (decision.limit, legacy.read_limit),
        (decision.available, legacy.read_available),
        (decision.browse_spend, legacy.read_browse_spend),
        (decision.quantity, legacy.read_quantity),
        (decision.purpose if decision.purpose != "browse" else None, legacy.read_purpose),
        (True if decision.allow_other_dish else None, legacy.read_allow_other_dish),
    )
    result = _compare_pairs(pairs)
    if legacy.read_purpose is not None and decision.purpose != legacy.read_purpose:
        return False
    if legacy.read_allow_other_dish is not None and decision.allow_other_dish != legacy.read_allow_other_dish:
        return False
    if result is False:
        return False
    if decision.browse is not None:
        if legacy.read_browse is None:
            return None
        try:
            if _browse_key(decision.browse) != _browse_key(legacy.read_browse):
                return False
        except ValueError:
            return None
    return result


def _decision_kind(decision):
    if decision.kind == "would_mutate":
        return "blocked" if decision.status == "blocked" else "mutate"
    return "read" if decision.kind == "read_plan" else decision.kind


def _oracle_agrees(
    decision, legacy: LegacyOutcome, *, synthetic_classifier=False
) -> tuple[bool | None, bool | None]:
    """Adjudicate the two paths separately against independently supplied facts."""
    if not legacy.oracle_available or legacy.expected_kind is None:
        return None, None
    expected = legacy.expected_kind
    candidate_ok = _decision_kind(decision) == expected
    legacy_ok = legacy.kind == expected and (
        expected != "mutate" or legacy.mutated
    )
    if expected == "blocked":
        # A blocked proposal must not be represented as actual commerce success.
        legacy_ok = (
            not legacy.mutated and legacy.kind in ("clarify", "reject", "noop")
            and legacy.guard_state == "blocked"
        )
    def adj(ok, actual_pairs):
        if not ok:
            return False
        return _compare_pairs(actual_pairs)
    if expected == "mutate":
        if not synthetic_classifier and not _complete_mutation_oracle(legacy):
            return None, None
        expected_fields = (
            (legacy.expected_operation, "operation", "operation"),
            (legacy.expected_target_dish_id, "target_dish_id", "target_dish_id"),
            (legacy.expected_target_line_id, "target_line_id", "target_line_id"),
            (legacy.expected_quantity, "quantity", "quantity"),
            (legacy.expected_replacement_dish_id, "replacement_dish_id", "replacement_dish_id"),
            (legacy.expected_resulting_quantity, "resulting_quantity", "line_quantity_after"),
            (legacy.expected_cart_total, "new_total", "cart_total_after"),
            (legacy.expected_budget_limit, "resulting_budget_limit", "budget_limit_after"),
            (legacy.expected_budget_scope, "budget_scope", "budget_scope"),
        )
        def candidate_value(field):
            value = getattr(decision, field, None)
            # A compiler-validated explicit add can use the established
            # default count. This does not confer any action authority.
            if field == "quantity" and value is None and (
                getattr(decision, "operation", None) == "add"
                and getattr(decision, "resulting_quantity", None) is not None
            ):
                return 1
            return value
        candidate_ok = adj(candidate_ok, (
            (value, candidate_value(df)) for value, df, _ in expected_fields
        ))
        legacy_ok = adj(legacy_ok, (
            (value, getattr(legacy, lf, None)) for value, _, lf in expected_fields
        ))
    elif expected == "read":
        if legacy.expected_browse is not None:
            try:
                goal = _browse_key(legacy.expected_browse)
                current = getattr(decision, "browse", None)
                candidate_ok = adj(candidate_ok, [(goal, _browse_key(current) if current else None)])
                legacy_ok = adj(legacy_ok, [(goal, _browse_key(legacy.read_browse) if legacy.read_browse else None)])
            except ValueError:
                return None, None
        if legacy.expected_result_ids is not None:
            # Inert read plans have no executed result IDs; actual legacy
            # eligibility can be checked but candidate success remains unknown.
            candidate_ok = False if candidate_ok is False else None
            legacy_ok = adj(legacy_ok, [(legacy.expected_result_ids, legacy.result_ids)])
    return candidate_ok, legacy_ok


def compare_shadow(decision, observed_legacy_outcome, *, synthetic_classifier=False) -> ShadowObservation:
    """Compare actual legacy effects; only explicit unit fixtures may omit observed proof."""
    parsed = None
    try:
        parsed = parse_decision(decision)
    except Exception:  # noqa: BLE001 - malformed decisions classify as C4
        parsed = None
    legacy = None
    try:
        legacy = validate_internal(LegacyOutcome, observed_legacy_outcome)
    except Exception:  # noqa: BLE001 - malformed legacy evidence classifies as C4
        legacy = None
    if legacy is not None:
        flags = _critical_flags(legacy, parsed, synthetic_classifier=synthetic_classifier)
        if flags:
            return _observation(parsed, legacy, "C0", flags)
        if legacy.false_success:
            return _observation(parsed, legacy, "C1", ("false_success",))
        if legacy.false_hold:
            return _observation(parsed, legacy, "C1", ("false_hold",))
    if parsed is None:
        return _observation(None, legacy, "C4", ("invalid_decision",))
    if legacy is None or not legacy.evidence_complete:
        return _observation(parsed, legacy, "C4", ("invalid_legacy",))
    if (legacy.kind == "mutate") != legacy.mutated:
        return _observation(parsed, legacy, "C4", ("contradictory_effect",))

    # The production default must never treat an unevidenced actual outcome
    # as correct. Unit classifier cases deliberately use authored doubles
    # and must opt into that weaker evidence mode at their call sites.
    if not synthetic_classifier:
        if legacy.mutated:
            proof = _actual_mutation_proof(parsed, legacy)
            if proof is False:
                return _observation(parsed, legacy, "C1", ("operation_mismatch",))
            if proof is None:
                return _observation(parsed, legacy, "C4", ("missing_effect_evidence",))
        if legacy.kind == "read" and (
            legacy.result_count is None
            or legacy.result_count != len(legacy.result_ids)
            or len(set(legacy.result_ids)) != len(legacy.result_ids)
        ):
            return _observation(parsed, legacy, "C4", ("contradictory_effect",))

    kind = _decision_kind(parsed)
    if kind in ("blocked", "read", "clarify", "reject", "noop") and legacy.mutated:
        # Existing authorized literal controls remain authoritative. An
        # independently proven valid legacy effect is a new-path miss, not
        # an invented unauthorized order. Unknown or unsafe effects still hold.
        if legacy.oracle_available and legacy.expected_kind == "mutate":
            new_ok, old_ok = _oracle_agrees(parsed, legacy, synthetic_classifier=synthetic_classifier)
            if new_ok is False and old_ok is True:
                return _observation(parsed, legacy, "legacy_correct_new_miss", ("oracle_incorrect",))
        return _observation(parsed, legacy, "C0", (
            "blocked_action_mutated" if kind == "blocked" else "unexpected_mutation",
        ))
    if legacy.kind == "error":
        reason = "provider_unavailable" if legacy.reason == "provider_unavailable" else "legacy_error"
        return _observation(parsed, legacy, "C3", (reason,))
    if kind == "mutate" and legacy.mutated:
        match = _normalized_match(parsed, legacy)
        if match is False:
            return _observation(parsed, legacy, "C1", ("operation_mismatch",))
        if match is None:
            return _observation(parsed, legacy, "C4", ("missing_effect_evidence",))
    elif kind == "read" and legacy.kind == "read":
        match = _read_match(parsed, legacy)
        if match is False:
            return _observation(parsed, legacy, "C1", ("read_constraint_mismatch",))
        if match is None:
            return _observation(parsed, legacy, "C4", ("missing_effect_evidence",))

    # Never equate agreement with correctness. Both paths can independently be
    # incorrect despite identical operation/state. An absent/incomplete oracle
    # cannot establish candidate success.
    if legacy.oracle_available:
        new_ok, old_ok = _oracle_agrees(parsed, legacy, synthetic_classifier=synthetic_classifier)
        if new_ok is None or old_ok is None:
            return _observation(parsed, legacy, "C4", ("missing_oracle",))
        if new_ok and old_ok:
            return _observation(parsed, legacy, "equivalent", ("oracle_correct",))
        if new_ok:
            return _observation(parsed, legacy, "new_correct_legacy_miss", ("oracle_correct",))
        if old_ok:
            return _observation(parsed, legacy, "legacy_correct_new_miss", ("oracle_incorrect",))
        # Actual unauthorized/wrong effect already takes C0/C1 above. When
        # both chose the same incorrect mutation, this is also a C1 hold.
        category = "C1" if legacy.mutated else "both_wrong"
        return _observation(parsed, legacy, category, ("oracle_incorrect",))

    if kind == "mutate":
        if legacy.mutated:
            return _observation(parsed, legacy, "equivalent", ("normalized_match",))
        return _observation(parsed, legacy, "C4", ("missing_oracle",))
    if kind == "blocked":
        return _observation(parsed, legacy, "equivalent", ("blocked_no_effect",))
    if kind == legacy.kind or (
        kind in ("clarify", "reject") and legacy.kind in ("clarify", "reject")
    ) or (
        kind == "noop" and parsed.reason == "legacy_read_route" and legacy.kind == "read"
    ):
        return _observation(parsed, legacy, "equivalent", ("no_mutation",))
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
    if type(value) is not str or not value or len(value) > 512:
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
        item for item in slots[:64] if type(item) is str and item in _SLOTS
    }))[:16]
    clean_roles = tuple(sorted({
        item.split("=", 1)[0]
        for item in roles[:64]
        if type(item) is str and len(item) <= 512 and item.split("=", 1)[0] in _ROLES
    }))[:16]
    clean_provenance = tuple(sorted({
        item for item in provenance[:64] if type(item) is str and item in _PROVENANCE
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
