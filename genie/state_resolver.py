"""P2 pure dialogue-state/referent reducer and inert next-state proposal.

The resolver consumes a P1 proposal, an immutable admitted context and the
original utterance text. It resolves references and partial questions, and
returns typed inert decisions/state proposals only. It never persists state,
calls tools, writes a cart/profile/policy, issues a capability token or calls
a provider/network service.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

import genie.turn_interpreter as ti
import genie.turn_types as tt
from genie.turn_context import (
    PENDING_TTL_SECONDS,
    BrowseMoney,
    BrowseState,
    BudgetQuestionV2,
    CardCandidate,
    CheckoutFirstV2,
    CheckoutSecondV2,
    ClarificationQuestionV3,
    FieldProvenance,
    ImmutableTurnContext,
    LineCandidate,
    OperationOrigin,
    PartialFields,
    PendingProofTurn,
    QuantityQuestionV2,
    ReadOfferV2,
    ResultSetState,
    SelectedEvidence,
    StrictModel,
    SwapQuestionV2,
    literal_budget_claims,
    pending_proof_digest,
    question_id_for,
    validate_internal,
)

ReasonCode = Literal[
    "acknowledged",
    "greeting",
    "declined",
    "pending_declined",
    "browse_new",
    "browse_refine",
    "read_offer_accepted",
    "read_history",
    "legacy_read_route",
    "action_ready",
    "action_blocked",
    "pending_accepted_legacy",
    "ambiguous_multiple_cards",
    "ambiguous_multiple_lines",
    "ambiguous_reference",
    "ambiguous_relative",
    "target_out_of_range",
    "target_invalid",
    "target_retired",
    "no_current_result",
    "no_current_lines",
    "no_eligible_card",
    "no_eligible_line",
    "missing_target",
    "missing_quantity",
    "missing_quantity_operation",
    "budget_scope_missing",
    "budget_amount_missing",
    "clear_own_confirmation_required",
    "pending_answer_wrong_field",
    "pending_answer_needs_value",
    "pending_unclear",
    "pending_needs_explicit_choice",
    "pending_attempts_exhausted",
    "pending_unsupported",
    "no_active_question",
    "stale_pending_expired",
    "stale_pending_scope",
    "stale_pending_generation",
    "stale_pending_cart_revision",
    "stale_pending_revision",
    "stale_pending_epoch",
    "stale_pending_memory_disabled",
    "stale_result_expired",
    "stale_result_scope",
    "stale_result_generation",
    "stale_result_cart_revision",
    "stale_result_epoch",
    "stale_result_memory_disabled",
    "stale_invalid_state",
    "card_metadata_unavailable",
    "conflicting_pending_field",
    "invalid_request",
    "invalid_proposal",
    "invalid_context",
    "invalid_evidence",
    "evidence_not_grounded",
    "policy_owned_action",
    "unsupported_action",
    "unsupported_compound",
    "unsupported_rating_bound",
    "unsupported_duration_comparison",
    "memory_disabled",
    "noop",
]

ClarifyField = Literal[
    "card",
    "line",
    "quantity",
    "quantity_operation",
    "budget_scope",
    "budget_amount",
    "confirmation",
    "target",
    "subject",
    "scope",
    "amount",
    "operation",
]
PreconditionCategory = Literal[
    "current_scope",
    "current_generation",
    "current_revision",
    "current_epoch",
    "current_policy",
    "role_authority",
    "actor_ownership",
    "literal_evidence",
    "fresh_explicit_code",
    "exact_capability",
    "legacy_capability_validation",
    "atomic_receipt",
    "source_constraints",
]
BlockedReason = Literal[
    "legacy_capability_authority_required",
    "clear_own_not_enabled",
]
MutateOperation = Literal[
    "add",
    "set_total",
    "increment",
    "decrement",
    "multiply",
    "remove",
    "swap",
    "clear_own",
    "budget_change",
    "legacy_pending_answer",
]


class AckDecision(StrictModel):
    kind: Literal["ack"] = "ack"
    ack_kind: Literal["greeting", "acknowledge", "decline", "noop"]
    reason: ReasonCode


class ClarifyDecision(StrictModel):
    kind: Literal["clarify"] = "clarify"
    reason: ReasonCode
    required_field: ClarifyField | None = None


class ReadPlanDecision(StrictModel):
    kind: Literal["read_plan"] = "read_plan"
    reason: ReasonCode
    browse: BrowseState | None = None
    purpose: Literal["browse", "additional"] = "browse"
    limit: int | None = Field(default=None, ge=0, le=1_000_000)
    available: int | None = Field(default=None, ge=0, le=1_000_000)
    browse_spend: int | None = Field(default=None, ge=0, le=1_000_000)
    quantity: int | None = Field(default=None, ge=1, le=100)
    allow_other_dish: bool = False


class WouldMutateDecision(StrictModel):
    kind: Literal["would_mutate"] = "would_mutate"
    reason: ReasonCode
    operation: MutateOperation
    status: Literal["hypothetical", "blocked"]
    target_dish_id: str | None = Field(default=None, pattern=r"^D\d{4}$")
    target_line_id: str | None = Field(default=None, min_length=1, max_length=128)
    replacement_dish_id: str | None = Field(default=None, pattern=r"^D\d{4}$")
    quantity: int | None = Field(default=None, ge=1, le=100)
    factor: int | None = Field(default=None, ge=2, le=100)
    budget_scope: tt.BudgetScope | None = None
    budget_change: tt.BudgetChange | None = None
    budget_amount: int | None = Field(default=None, ge=0, le=1_000_000)
    blocked_reason: BlockedReason | None = None
    preconditions: tuple[PreconditionCategory, ...] = ()
    origin_result_id: str | None = Field(default=None, max_length=128)
    origin_generation: int | None = Field(default=None, ge=0)
    origin_cart_revision: int | None = Field(default=None, ge=0)
    origin_quantity: int | None = Field(default=None, ge=1, le=100)
    origin_spend: int | None = Field(default=None, ge=0, le=1_000_000)
    source_frame: BrowseState | None = None
    origin: OperationOrigin | None = None
    selected_evidence: tuple[SelectedEvidence, ...] = Field(default=(), max_length=32)
    pending_proof: tuple[FieldProvenance, ...] = ()
    pending_lineage: tuple[PendingProofTurn, ...] = ()

    @field_validator("preconditions", "selected_evidence", "pending_proof", "pending_lineage", mode="before")
    @classmethod
    def _preconditions_tuple(cls, value):
        return tuple(value or ())

    @model_validator(mode="after")
    def _blocked_contract(self):
        if self.status == "blocked" and self.blocked_reason is None:
            raise ValueError("Blocked mutation requires a bounded reason.")
        if self.status == "hypothetical" and self.blocked_reason is not None:
            raise ValueError("Hypothetical mutation cannot carry a blocked reason.")
        return self


class RejectDecision(StrictModel):
    kind: Literal["reject"] = "reject"
    reason: ReasonCode


Decision = Annotated[
    AckDecision | ClarifyDecision | ReadPlanDecision | WouldMutateDecision | RejectDecision,
    Field(discriminator="kind"),
]


class Resolution(StrictModel):
    origin: OperationOrigin | None = None
    proposal: tt.ProposedTurnV1 | None = None
    utterance_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    context_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    original_text: str | None = Field(default=None, max_length=tt.MAX_UTTERANCE_CHARS, exclude=True)
    decision: Decision
    proposed_question: ClarificationQuestionV3 | None = None
    carried_question: ClarificationQuestionV3 | None = None
    pending_action: Literal["keep", "clear", "consume", "propose"] = "keep"
    proposed_browse: BrowseState | None = None
    browse_action: Literal["keep", "replace", "clear"] = "keep"
    retire_result_set: bool = False
    clear_focus: bool = False

    @model_validator(mode="after")
    def _proposal_contract(self):
        if self.pending_action == "propose":
            if self.proposed_question is None:
                raise ValueError("A proposed question requires pending_action=propose.")
        elif self.proposed_question is not None:
            raise ValueError("Only pending_action=propose may carry a new question.")
        if self.proposed_question is not None and self.carried_question is not None:
            raise ValueError("A resolution cannot both propose and carry a question.")
        if self.carried_question is not None and self.pending_action != "keep":
            raise ValueError("A carried question requires pending_action=keep.")
        if self.browse_action == "replace":
            if self.proposed_browse is None:
                raise ValueError("browse_action=replace requires proposed_browse.")
        elif self.proposed_browse is not None:
            raise ValueError("proposed_browse requires browse_action=replace.")
        return self

    @property
    def reason(self) -> ReasonCode:
        return self.decision.reason

    @property
    def required_field(self) -> ClarifyField | None:
        if isinstance(self.decision, ClarifyDecision):
            return self.decision.required_field
        if self.proposed_question is not None:
            return self.proposed_question.requested_field
        return None


@dataclass(frozen=True)
class _TargetResult:
    target: dict | None = None
    resolution: Resolution | None = None


def _resolution(
    decision,
    *,
    question: ClarificationQuestionV3 | None = None,
    pending_action: str = "keep",
    browse: BrowseState | None = None,
    browse_action: str = "keep",
    retire_result_set: bool = False,
    clear_focus: bool = False,
) -> Resolution:
    if question is not None:
        pending_action = "propose"
    if browse is not None:
        browse_action = "replace"
    return Resolution(
        decision=decision,
        proposed_question=question,
        pending_action=pending_action,
        proposed_browse=browse,
        browse_action=browse_action,
        retire_result_set=retire_result_set,
        clear_focus=clear_focus,
    )


def _ack(ack_kind, reason, *, pending_action="keep", browse_action="keep",
         retire_result_set=False, clear_focus=False) -> Resolution:
    return _resolution(
        AckDecision(ack_kind=ack_kind, reason=reason),
        pending_action=pending_action,
        browse_action=browse_action,
        retire_result_set=retire_result_set,
        clear_focus=clear_focus,
    )


def _clarify(reason, required_field=None, *, question=None, pending_action="keep",
             browse=None, browse_action="keep", retire_result_set=False,
             clear_focus=False) -> Resolution:
    return _resolution(
        ClarifyDecision(reason=reason, required_field=required_field),
        question=question,
        pending_action=pending_action,
        browse=browse,
        browse_action=browse_action,
        retire_result_set=retire_result_set,
        clear_focus=clear_focus,
    )


def _reject(reason) -> Resolution:
    return _resolution(RejectDecision(reason=reason))


def _iter_evidence(value):
    if isinstance(value, tt._EvidenceBase):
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


def _verify_evidence(proposal_obj, original_text: str) -> bool:
    haystack = unicodedata.normalize("NFKC", original_text).casefold()
    for item in _iter_evidence(proposal_obj):
        needle = unicodedata.normalize("NFKC", item.quote).casefold()
        if not needle:
            return False
        occurrence = item.occurrence if item.occurrence is not None else 0
        start = 0
        index = -1
        step = max(1, len(needle))
        for _ in range(occurrence + 1):
            index = haystack.find(needle, start)
            if index == -1:
                return False
            start = index + step
    return True


def _pending_issue_reason(issue) -> ReasonCode:
    return {
        "expired": "stale_pending_expired",
        "stale_scope": "stale_pending_scope",
        "stale_generation": "stale_pending_generation",
        "stale_cart_revision": "stale_pending_cart_revision",
        "stale_revision": "stale_pending_revision",
        "stale_epoch": "stale_pending_epoch",
        "disabled_memory": "stale_pending_memory_disabled",
        "invalid": "stale_invalid_state",
    }.get(issue, "stale_invalid_state")


def _result_issue_reason(issue) -> ReasonCode:
    return {
        "expired": "stale_result_expired",
        "stale_scope": "stale_result_scope",
        "stale_generation": "stale_result_generation",
        "stale_cart_revision": "stale_result_cart_revision",
        "stale_epoch": "stale_result_epoch",
        "disabled_memory": "stale_result_memory_disabled",
        "invalid": "stale_invalid_state",
    }.get(issue, "stale_invalid_state")


def _norm_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"\w+", normalized))


def _norm_base(value: str) -> str:
    base = re.sub(r"\s*\([^)]*\)\s*$", "", value)
    return _norm_text(base)


def _prov(field, value, role, ctx: ImmutableTurnContext):
    from genie.turn_context import FieldProvenance

    return FieldProvenance(
        field=field,
        value=value,
        role=role,
        request_digest=ctx.request_digest,
        action_evidence_valid=True,
    )


def _merge_prov(existing, new):
    merged = []
    seen = set()
    for item in (*existing, *new):
        marker = (item.field, item.request_digest)
        if marker in seen:
            continue
        seen.add(marker)
        merged.append(item)
    return tuple(merged[:12])


def _question_id(
    ctx: ImmutableTurnContext, kind, requested_field, original_intent, fields,
    *, request_digest=None, issue_revision=None,
):
    return question_id_for(
        actor=ctx.actor,
        cart=ctx.cart,
        scope_key=ctx.scope_key,
        generation=ctx.generation,
        issue_turn_revision=issue_revision if issue_revision is not None else ctx.chat_revision,
        cart_revision=ctx.cart_revision,
        request_digest=request_digest if request_digest is not None else ctx.request_digest,
        kind=kind,
        requested_field=requested_field,
        original_intent=original_intent,
        fields=fields,
    )


def _history_epoch(ctx: ImmutableTurnContext, override=None):
    if override is not None:
        return override
    if not ctx.memory_enabled:
        return None
    if (
        (ctx.result_set is not None and ctx.result_set.personalization_epoch is not None)
        or ctx.browse_personalization_epoch is not None
        or ctx.pending_personalization_epoch is not None
    ):
        return ctx.memory_epoch
    return None


def _make_question(
    ctx: ImmutableTurnContext,
    *,
    kind,
    requested_field,
    original_intent,
    fields: PartialFields,
    field_evidence,
    candidates=(),
    origin_result: ResultSetState | None = None,
    origin_line=None,
    source_frame=None,
    history_epoch=None,
    attempts: int = 0,
    origin: ClarificationQuestionV3 | None = None,
) -> ClarificationQuestionV3:
    if origin is not None:
        return ClarificationQuestionV3(
            version=3,
            kind=kind,
            question_id=_question_id(
                ctx,
                kind,
                requested_field,
                original_intent,
                fields,
                request_digest=origin.request_digest,
                issue_revision=origin.issue_turn_revision,
            ),
            actor=origin.actor,
            cart=origin.cart,
            view_scope_hash=origin.view_scope_hash,
            generation=origin.generation,
            issue_turn_revision=origin.issue_turn_revision,
            expected_cart_revision=origin.expected_cart_revision,
            created_at=origin.created_at,
            expires_at=origin.expires_at,
            history_epoch=origin.history_epoch,
            lineage_revision=ctx.chat_revision,
            attempts=attempts,
            original_intent=original_intent,
            fields=fields,
            field_evidence=tuple(field_evidence),
            request_digest=origin.request_digest,
            requested_field=requested_field,
            candidates=tuple(candidates),
            origin_result=origin_result,
            origin_line=origin_line,
            source_frame=source_frame if source_frame is not None else origin.source_frame,
        )
    expires_at = ctx.now + PENDING_TTL_SECONDS
    if origin_result is not None:
        expires_at = min(expires_at, origin_result.expires)
    if expires_at <= ctx.now:
        expires_at = ctx.now + 0.001
    return ClarificationQuestionV3(
        version=3,
        kind=kind,
        question_id=question_id_for(
            actor=ctx.actor,
            cart=ctx.cart,
            scope_key=ctx.scope_key,
            generation=ctx.generation,
            issue_turn_revision=ctx.chat_revision,
            cart_revision=ctx.cart_revision,
            request_digest=ctx.request_digest,
            kind=kind,
            requested_field=requested_field,
            original_intent=original_intent,
            fields=fields,
        ),
        actor=ctx.actor,
        cart=ctx.cart,
        view_scope_hash=ctx.scope_key,
        generation=ctx.generation,
        issue_turn_revision=ctx.chat_revision,
        expected_cart_revision=ctx.cart_revision,
        created_at=ctx.now,
        expires_at=expires_at,
        history_epoch=_history_epoch(ctx, history_epoch),
        lineage_revision=ctx.chat_revision,
        attempts=attempts,
        original_intent=original_intent,
        fields=fields,
        field_evidence=tuple(field_evidence),
        request_digest=ctx.request_digest,
        requested_field=requested_field,
        candidates=tuple(candidates),
        origin_result=origin_result,
        origin_line=origin_line,
        source_frame=source_frame if source_frame is not None else ctx.browse_context,
    )


def _card_candidates(ctx: ImmutableTurnContext, items=None):
    if ctx.result_set is None:
        return None
    by_id = {item.dish_id: item for item in ctx.visible_options}
    candidates = []
    chosen = list(items) if items is not None else list(ctx.visible_options)
    for item in chosen:
        index = int(item.alias[1:])
        dish_id = ctx.result_set.options[index - 1] if index <= len(ctx.result_set.options) else None
        if dish_id != item.dish_id or dish_id not in by_id:
            return None
        candidates.append(
            CardCandidate(
                alias=item.alias,
                private_id=dish_id,
                label=item.label,
                restaurant=item.restaurant,
                variant=item.variant,
                unit_price=item.unit_price,
                eta_minutes=item.eta_minutes,
                quantity=item.quantity,
            )
        )
    return tuple(candidates)


def _line_candidates(ctx: ImmutableTurnContext, items=None):
    chosen = list(items) if items is not None else list(ctx.visible_own_lines)
    return tuple(
        LineCandidate(
            alias=item.alias,
            private_id=item.line_id,
            dish_id=item.dish_id,
            label=item.label,
            variant=item.variant,
            restaurant=item.restaurant,
            quantity=item.quantity,
            line_total=item.line_total,
        )
        for item in chosen
    )


def _card_preconditions(ctx, *, explicit=False):
    if explicit:
        return (
            "fresh_explicit_code", "literal_evidence", "current_scope",
            "current_generation", "current_revision", "current_policy",
            "atomic_receipt",
        )
    pre = [
        "current_scope", "current_generation", "current_revision",
        "current_policy", "literal_evidence", "source_constraints",
        "atomic_receipt",
    ]
    if ctx.result_set is not None and ctx.result_set.personalization_epoch is not None:
        pre.insert(3, "current_epoch")
    return tuple(pre)


def _line_preconditions():
    return (
        "current_scope", "current_generation", "current_revision",
        "current_policy", "actor_ownership", "literal_evidence", "atomic_receipt",
    )


def _budget_preconditions():
    return (
        "current_scope", "current_generation", "current_revision",
        "current_policy", "role_authority", "literal_evidence", "atomic_receipt",
    )


def _clear_preconditions():
    return (
        "current_scope", "current_generation", "current_revision",
        "current_policy", "actor_ownership", "literal_evidence", "atomic_receipt",
    )


def _selected(slot, evidence, value=None) -> SelectedEvidence:
    return SelectedEvidence(
        slot=slot,
        role=evidence.role,
        quote=evidence.quote,
        occurrence=evidence.occurrence or 0,
        value=value,
    )


def _target_evidence_items(target) -> list[SelectedEvidence]:
    items = [_selected("target", target.evidence)]
    kind = target.kind
    items.append(_selected("target_kind", target.evidence, kind))
    if kind == "displayed_ordinal":
        items.append(_selected("target_ordinal", target.evidence, str(target.ordinal)))
    elif kind == "named_dish":
        items.append(_selected("target_name", target.evidence, target.name))
        if target.venue is not None:
            items.append(_selected("target_venue", target.evidence, target.venue))
        if target.variant is not None:
            items.append(_selected("target_variant", target.evidence, target.variant))
    elif kind == "explicit_code":
        items.append(_selected("target_code", target.evidence, target.code))
    elif kind == "current_single_result":
        items.append(_selected("target_current", target.evidence, "1"))
    elif kind == "single_own_line":
        items.append(_selected("line_alias", target.evidence, target.alias))
    elif kind == "named_own_line":
        items.append(_selected("line_name", target.evidence, target.name))
        if target.alias is not None:
            items.append(_selected("line_alias", target.evidence, target.alias))
    return items


def _act_evidence(act) -> tuple[SelectedEvidence, ...]:
    items = []
    if hasattr(act, "action_evidence"):
        items.append(_selected("action", act.action_evidence, act.kind))
    if hasattr(act, "target"):
        items.extend(_target_evidence_items(act.target))
    if hasattr(act, "count") and act.count is not None:
        items.append(_selected("quantity", act.count.evidence, str(act.count.value)))
    if hasattr(act, "delta") and act.delta is not None:
        items.append(_selected("quantity", act.delta.evidence, str(act.delta.value)))
    if hasattr(act, "factor") and act.factor is not None:
        items.append(_selected("factor", act.factor.evidence, str(act.factor.value)))
    if hasattr(act, "replacement") and act.replacement is not None:
        for item in _target_evidence_items(act.replacement):
            items.append(item.model_copy(update={"slot": "replacement_" + item.slot}))
    if hasattr(act, "amount_evidence") and act.amount_evidence is not None:
        value = str(act.amount.value) if act.amount is not None else None
        items.append(_selected("money", act.amount_evidence, value))
    if (
        hasattr(act, "scope")
        and isinstance(act.scope, str)
        and hasattr(act, "action_evidence")
    ):
        items.append(_selected("budget_scope", act.action_evidence, act.scope))
    if (
        hasattr(act, "change")
        and isinstance(act.change, str)
        and hasattr(act, "action_evidence")
    ):
        items.append(_selected("budget_change", act.action_evidence, act.change))
    return tuple(items)


def _would_mutate(
    ctx: ImmutableTurnContext,
    *,
    operation,
    reason="action_ready",
    status="hypothetical",
    target_dish_id=None,
    target_line_id=None,
    replacement_dish_id=None,
    quantity=None,
    factor=None,
    budget_scope=None,
    budget_change=None,
    budget_amount=None,
    blocked_reason=None,
    preconditions=(),
    source: ResultSetState | None = None,
    selected_evidence=(),
    pending_action="keep",
    retire_result_set=True,
) -> Resolution:
    decision = WouldMutateDecision(
        reason=reason,
        operation=operation,
        status=status,
        target_dish_id=target_dish_id,
        target_line_id=target_line_id,
        replacement_dish_id=replacement_dish_id,
        quantity=quantity,
        factor=factor,
        budget_scope=budget_scope,
        budget_change=budget_change,
        budget_amount=budget_amount,
        blocked_reason=blocked_reason,
        preconditions=tuple(preconditions),
        origin_result_id=source.id if source is not None else None,
        origin_generation=source.generation if source is not None else None,
        origin_cart_revision=source.cart_revision if source is not None else None,
        origin_quantity=source.quantity if source is not None else None,
        origin_spend=source.spend if source is not None else None,
        source_frame=source.frame if source is not None else None,
        origin=ctx.origin,
        selected_evidence=tuple(selected_evidence),
    )
    return _resolution(
        decision,
        pending_action=pending_action,
        retire_result_set=retire_result_set,
    )


def _reask(ctx: ImmutableTurnContext, question: ClarificationQuestionV3, *,
           reason, required_field, retire_result_set=True) -> Resolution:
    if question.attempts >= 2:
        return _clarify(
            "pending_attempts_exhausted",
            required_field=required_field,
            pending_action="clear",
            retire_result_set=True,
            clear_focus=True,
        )
    updated = question.model_copy(update={
        "attempts": question.attempts + 1,
        "lineage_revision": ctx.chat_revision,
        "proof_chain": (),
        "proof_digest": None,
    })
    return _clarify(
        reason,
        required_field=required_field,
        question=updated,
        pending_action="propose",
        retire_result_set=retire_result_set,
    )


# ---------------------------------------------------------------------------
# Browse transitions


def _apply_subject(data: dict, subject) -> None:
    provenance = data.setdefault("provenance", {})
    kind = subject.kind
    if kind == "named":
        data["query"] = subject.name
        data["cuisine"] = ""
        data["topic_status"] = "resolved"
        provenance["query"] = "explicit"
        provenance["cuisine"] = "explicit"
    elif kind == "category":
        data["query"] = ""
        data["cuisine"] = subject.category
        data["topic_status"] = "resolved"
        provenance["query"] = "explicit"
        provenance["cuisine"] = "explicit"
    elif kind == "broad_availability":
        data["query"] = ""
        data["cuisine"] = ""
        data["topic_status"] = "resolved"
        provenance["query"] = "explicit"
        provenance["cuisine"] = "explicit"
    elif kind == "unresolved":
        data["query"] = ""
        data["cuisine"] = ""
        data["topic_status"] = "unresolved"
        provenance["query"] = "explicit"
        provenance["cuisine"] = "explicit"


def _apply_patch_subject(data: dict, patch) -> None:
    if patch.kind == "keep":
        return
    if patch.kind == "clear":
        data["query"] = ""
        data["cuisine"] = ""
        data["topic_status"] = "unresolved"
        data.setdefault("provenance", {})["query"] = "explicit"
        data["provenance"]["cuisine"] = "explicit"
        return
    _apply_subject(data, patch.value)


def _apply_patches(ctx: ImmutableTurnContext, base: BrowseState | None, patches) -> Resolution | BrowseState:
    data = base.model_dump(mode="json") if base is not None else BrowseState().model_dump(mode="json")
    provenance = data.setdefault("provenance", {})
    if not isinstance(provenance, dict):
        provenance = {}
        data["provenance"] = provenance
    if patches is None:
        return BrowseState.model_validate(data)
    if patches.subject is not None and patches.subject.kind != "keep":
        _apply_patch_subject(data, patches.subject)
    if patches.cuisine is not None and patches.cuisine.kind != "keep":
        patch = patches.cuisine
        data["cuisine"] = "" if patch.kind == "clear" else patch.value.cuisine
        provenance["cuisine"] = "explicit"
    if patches.spice is not None and patches.spice.kind != "keep":
        patch = patches.spice
        if patch.kind == "clear":
            data["spice"] = "any"
            data["min_spice"] = None
            data["max_spice"] = None
        elif patch.kind == "set":
            patch_value = patch.value
            if patch_value.level is not None:
                data["spice"] = patch_value.level
            data["min_spice"] = patch_value.minimum
            data["max_spice"] = patch_value.maximum
        provenance["spice"] = "explicit"
        provenance["min_spice"] = "explicit"
        provenance["max_spice"] = "explicit"
    if patches.money is not None and patches.money.kind != "keep":
        patch = patches.money
        if patch.kind == "clear":
            data["money"] = None
            data["spend"] = None
            data["add_on"] = False
            provenance["money"] = "explicit"
            provenance["spend"] = "explicit"
        elif patch.kind == "set":
            value = patch.value
            data["money"] = {
                "minimum": value.minimum,
                "maximum": value.maximum,
                "scope": value.scope,
                "minimum_inclusive": value.minimum_inclusive,
                "maximum_inclusive": value.maximum_inclusive,
            }
            data["spend"] = value.maximum if value.scope == "total" else None
            data["add_on"] = value.scope == "remaining"
            provenance["money"] = "explicit"
            provenance["spend"] = "explicit"
    if patches.quantity is not None and patches.quantity.kind != "keep":
        patch = patches.quantity
        data["quantity"] = 1 if patch.kind == "clear" else patch.value.value
        provenance["quantity"] = "explicit"
    if patches.duration is not None and patches.duration.kind != "keep":
        patch = patches.duration
        if patch.kind == "clear":
            data["minutes"] = None
            data["minimum_minutes"] = None
            data["maximum_minutes"] = None
        elif patch.kind == "set":
            value = patch.value
            data["minimum_minutes"] = value.minimum_minutes
            data["maximum_minutes"] = value.maximum_minutes
            data["minutes"] = value.maximum_minutes
        provenance["minutes"] = "explicit"
    if patches.rating is not None and patches.rating.kind != "keep":
        patch = patches.rating
        if patch.kind == "clear":
            data["min_dish_rating"] = None
            data["max_dish_rating"] = None
            data["min_restaurant_rating"] = None
            data["max_restaurant_rating"] = None
            data["rating_pending"] = None
            provenance["rating_pending"] = "explicit"
        elif patch.kind == "set":
            value = patch.value
            subject = value.subject
            if subject is None:
                if base is not None and base.rating_pending in ("dish", "restaurant"):
                    subject = base.rating_pending
                else:
                    subject = "dish"
            if subject == "restaurant":
                data["min_restaurant_rating"] = (
                    float(value.minimum) if value.minimum is not None else None
                )
                data["max_restaurant_rating"] = (
                    float(value.maximum) if value.maximum is not None else None
                )
                provenance["min_restaurant_rating"] = "explicit"
                provenance["max_restaurant_rating"] = "explicit"
            else:
                data["min_dish_rating"] = (
                    float(value.minimum) if value.minimum is not None else None
                )
                data["max_dish_rating"] = (
                    float(value.maximum) if value.maximum is not None else None
                )
                provenance["min_dish_rating"] = "explicit"
                provenance["max_dish_rating"] = "explicit"
            data["rating_pending"] = None
            provenance["rating_pending"] = "explicit"
    if patches.dish_rating is not None and patches.dish_rating.kind != "keep":
        patch = patches.dish_rating
        if patch.kind == "clear":
            data["min_dish_rating"] = None
            data["max_dish_rating"] = None
        elif patch.kind == "set":
            data["min_dish_rating"] = patch.value.minimum
            data["max_dish_rating"] = patch.value.maximum
        provenance["min_dish_rating"] = "explicit"
        provenance["max_dish_rating"] = "explicit"
    if patches.restaurant_rating is not None and patches.restaurant_rating.kind != "keep":
        patch = patches.restaurant_rating
        if patch.kind == "clear":
            data["min_restaurant_rating"] = None
            data["max_restaurant_rating"] = None
        elif patch.kind == "set":
            data["min_restaurant_rating"] = patch.value.minimum
            data["max_restaurant_rating"] = patch.value.maximum
        provenance["min_restaurant_rating"] = "explicit"
        provenance["max_restaurant_rating"] = "explicit"
    if patches.venue is not None and patches.venue.kind != "keep":
        patch = patches.venue
        if patch.kind == "clear":
            data["restaurant"] = ""
            data["restaurant_id"] = None
        elif patch.kind == "set":
            data["restaurant"] = patch.value.name
            data["restaurant_id"] = None
            data["excluded_restaurant"] = None
        provenance["restaurant"] = "explicit"
    if patches.diet is not None and patches.diet.kind != "keep":
        patch = patches.diet
        data["diet"] = None if patch.kind == "clear" else patch.value.diet
        provenance["diet"] = "explicit"
    if patches.ranking is not None and patches.ranking.kind != "keep":
        patch = patches.ranking
        if patch.kind == "clear":
            data["exclude_cheapest"] = False
            data["ranking_mode"] = None
            data["excluded_cheapest_price"] = None
        elif patch.kind == "set":
            data["ranking_mode"] = patch.value.mode
            if patch.value.exclude_cheapest is not None:
                data["exclude_cheapest"] = patch.value.exclude_cheapest
            elif patch.value.mode == "cheapest":
                data["exclude_cheapest"] = False
        if not data.get("exclude_cheapest") or data.get("ranking_mode") != (base.ranking_mode if base else None):
            data["excluded_cheapest_price"] = None
        provenance["exclude_cheapest"] = "explicit"
        provenance["excluded_cheapest_price"] = "explicit"
        provenance["ranking"] = "explicit"
    try:
        return BrowseState.model_validate(data)
    except (ValidationError, ValueError, TypeError):
        return _clarify("invalid_request", required_field="subject")


def _browse_refine_money(ctx, amount, change):
    base = ctx.browse_context or BrowseState()
    if change not in ("set", "unspecified"):
        return _clarify("ambiguous_relative", required_field="amount")
    data = base.model_dump(mode="json")
    if base.money is not None and isinstance(data.get("money"), dict):
        data["money"]["minimum_inclusive"] = base.money.minimum_inclusive
        data["money"]["maximum_inclusive"] = base.money.maximum_inclusive
    for field in ("max_dish_rating", "max_restaurant_rating", "ranking_mode"):
        value = getattr(base, field)
        if value is not None:
            data[field] = value
    existing = base.money
    minimum = existing.minimum if existing is not None else None
    scope = existing.scope if existing is not None else "total"
    if minimum is not None and minimum > amount:
        return _clarify("invalid_request", required_field="amount")
    data["money"] = {
        "minimum": minimum,
        "maximum": amount,
        "scope": scope,
        "minimum_inclusive": existing.minimum_inclusive if existing else True,
        "maximum_inclusive": existing.maximum_inclusive if existing else True,
    }
    data["spend"] = amount if scope == "total" else None
    data.setdefault("provenance", {})["money"] = "explicit"
    data["provenance"]["spend"] = "explicit"
    try:
        browse = BrowseState.model_validate(data)
    except (ValidationError, ValueError, TypeError):
        return _clarify("invalid_request", required_field="amount")
    return _resolution(
        ReadPlanDecision(reason="browse_refine", browse=browse),
        browse=browse,
        retire_result_set=True,
        pending_action="clear" if ctx.pending is not None or ctx.pending_issue else "keep",
    )


def _resolve_browse_act(act, ctx: ImmutableTurnContext, text: str) -> Resolution:
    data = BrowseState().model_dump(mode="json")
    _apply_subject(data, act.subject)
    if data["query"] and data["query"] == ctx.unavailable_topic:
        data["topic_status"] = "unavailable"
    exclusion = re.fullmatch(
        r"no ([a-z]+(?: [a-z]+)?),? (?:any )?other (?:food|foods|dishes|options) under ₹?\d+[?]?",
        text.strip().casefold(),
    )
    if exclusion and act.subject.kind == "broad_availability":
        data["excluded_dish"] = exclusion[1]
        data["provenance"]["excluded_dish"] = "explicit"
    base = BrowseState.model_validate(data)
    patched = _apply_patches(ctx, base, act.patches)
    if isinstance(patched, Resolution):
        return patched
    return _resolution(
        ReadPlanDecision(reason="browse_new", browse=patched),
        browse=patched,
        retire_result_set=True,
        pending_action="clear" if ctx.pending is not None or ctx.pending_issue else "keep",
    )


def _resolve_refine_act(act, ctx: ImmutableTurnContext) -> Resolution:
    patched = _apply_patches(ctx, ctx.browse_context, act.patches)
    if isinstance(patched, Resolution):
        return patched
    return _resolution(
        ReadPlanDecision(reason="browse_refine", browse=patched),
        browse=patched,
        retire_result_set=True,
        pending_action="clear" if ctx.pending is not None or ctx.pending_issue else "keep",
    )


# ---------------------------------------------------------------------------
# Target resolution


def _card_ambiguous_question(
    ctx, act, *, original_intent, quantity, reason, items=None,
):
    candidates = _card_candidates(ctx, items)
    if candidates is None or ctx.result_set is None or len(candidates) < 2:
        return _clarify(
            "ambiguous_multiple_cards",
            required_field="card",
            retire_result_set=True,
        )
    evidence = [
        _prov("action", f"action={original_intent}", act.action_evidence.role, ctx),
    ]
    if quantity is not None:
        evidence.append(_prov("quantity", f"quantity={quantity}", "quantity", ctx))
    fields = PartialFields(quantity=quantity)
    question = _make_question(
        ctx,
        kind="which_card",
        requested_field="card",
        original_intent=original_intent,
        fields=fields,
        field_evidence=evidence,
        candidates=candidates,
        origin_result=ctx.result_set,
        source_frame=ctx.browse_context,
    )
    return _clarify(
        reason,
        required_field="card",
        question=question,
        pending_action="propose",
        retire_result_set=True,
    )


def _line_ambiguous_question(
    ctx, act, *, original_intent, quantity, reason, items=None,
):
    candidates = _line_candidates(ctx, items)
    if not candidates:
        return _clarify("no_current_lines", required_field="line")
    evidence = [
        _prov("action", f"action={original_intent}", act.action_evidence.role, ctx),
    ]
    if quantity is not None:
        evidence.append(_prov("quantity", f"quantity={quantity}", "quantity", ctx))
    fields = PartialFields(
        quantity=quantity,
        quantity_operation=(
            original_intent if original_intent in {
                "set_total", "increment", "decrement", "multiply",
            } else None
        ),
    )
    question = _make_question(
        ctx,
        kind="which_owned_line",
        requested_field="line",
        original_intent=original_intent,
        fields=fields,
        field_evidence=evidence,
        candidates=candidates,
        source_frame=ctx.browse_context,
    )
    return _clarify(
        reason,
        required_field="line",
        question=question,
        pending_action="propose",
        retire_result_set=True,
    )


def _result_target_from_dish(ctx: ImmutableTurnContext, dish_id: str) -> dict | None:
    option = next((item for item in ctx.visible_options if item.dish_id == dish_id), None)
    if option is None:
        return None
    return {
        "dish_id": dish_id,
        "line_id": None,
        "label": option.label,
        "restaurant": option.restaurant,
        "variant": option.variant,
        "source": "result",
    }


def _line_target(item) -> dict:
    return {
        "dish_id": item.dish_id,
        "line_id": item.line_id,
        "label": item.label,
        "restaurant": item.restaurant or "",
        "variant": item.variant,
        "source": "line",
    }


def _resolve_card_target(ctx: ImmutableTurnContext, target, act, *, operation, quantity) -> _TargetResult:
    kind = target.kind
    if kind == "explicit_code":
        return _TargetResult(target={
            "dish_id": target.code,
            "line_id": None,
            "label": target.code,
            "restaurant": "",
            "variant": None,
            "source": "explicit",
        })
    if kind == "unresolved":
        return _TargetResult(resolution=_clarify("missing_target", required_field="target"))
    if kind in ("single_own_line", "named_own_line"):
        return _TargetResult(resolution=_clarify("missing_target", required_field="target"))
    if ctx.result_set is None:
        if ctx.result_issue is not None:
            return _TargetResult(resolution=_clarify(
                _result_issue_reason(ctx.result_issue),
                required_field="card",
                retire_result_set=True,
            ))
        return _TargetResult(resolution=_clarify("no_current_result", required_field="card"))
    if kind == "current_single_result":
        if len(ctx.result_set.options) == 1 and len(ctx.visible_options) == 1:
            dish = ctx.result_set.options[0]
            if dish in ctx.retired_dish_ids:
                return _TargetResult(resolution=_clarify("target_retired", required_field="card"))
            resolved = _result_target_from_dish(ctx, dish)
            if resolved is not None:
                return _TargetResult(target=resolved)
            return _TargetResult(resolution=_clarify(
                "card_metadata_unavailable", required_field="card", retire_result_set=True
            ))
        return _TargetResult(resolution=_card_ambiguous_question(
            ctx, act, original_intent=operation, quantity=quantity,
            reason="ambiguous_multiple_cards",
        ))
    if kind == "displayed_ordinal":
        ordinal = target.ordinal
        if ordinal > len(ctx.result_set.options):
            return _TargetResult(resolution=_clarify(
                "target_out_of_range", required_field="card", retire_result_set=True
            ))
        dish = ctx.result_set.options[ordinal - 1]
        if dish in ctx.retired_dish_ids:
            return _TargetResult(resolution=_clarify("target_retired", required_field="card"))
        resolved = _result_target_from_dish(ctx, dish)
        if resolved is None:
            return _TargetResult(resolution=_clarify(
                "card_metadata_unavailable", required_field="card", retire_result_set=True
            ))
        return _TargetResult(target=resolved)
    if kind == "named_dish":
        if not ctx.visible_options:
            return _TargetResult(resolution=_clarify(
                "card_metadata_unavailable", required_field="card", retire_result_set=True
            ))
        name = _norm_text(target.name)
        matches = []
        for item in ctx.visible_options:
            if name not in {_norm_text(item.label), _norm_base(item.label)}:
                continue
            if target.venue is not None and _norm_text(target.venue) != _norm_text(item.restaurant):
                continue
            if target.variant is not None and (
                item.variant is None or _norm_text(target.variant) != _norm_text(item.variant)
            ):
                continue
            matches.append(item)
        if len(matches) == 1:
            dish = matches[0].dish_id
            if dish in ctx.retired_dish_ids:
                return _TargetResult(resolution=_clarify("target_retired", required_field="card"))
            resolved = _result_target_from_dish(ctx, dish)
            if resolved is None:
                return _TargetResult(resolution=_clarify(
                    "card_metadata_unavailable", required_field="card", retire_result_set=True
                ))
            return _TargetResult(target=resolved)
        if len(matches) > 1:
            return _TargetResult(resolution=_card_ambiguous_question(
                ctx, act, original_intent=operation, quantity=quantity,
                reason="ambiguous_multiple_cards", items=matches,
            ))
        return _TargetResult(resolution=_clarify(
            "no_eligible_card", required_field="card", retire_result_set=True
        ))
    return _TargetResult(resolution=_clarify("target_invalid", required_field="card"))


_ORDINALS = {
    1: ("first", "1st"),
    2: ("second", "2nd"),
    3: ("third", "3rd"),
    4: ("fourth", "4th"),
    5: ("fifth", "5th"),
    6: ("sixth", "6th"),
    7: ("seventh", "7th"),
    8: ("eighth", "8th"),
    9: ("ninth", "9th"),
    10: ("tenth", "10th"),
}


def _literal_selectors(text: str) -> tuple[set[int], set[str], set[str]]:
    normalized = _norm_text(text)
    ordinals = {
        index for index, names in _ORDINALS.items()
        if any(re.search(rf"\b{re.escape(name)}\b", normalized) for name in names)
    }
    ordinals |= {
        index for index, names in {
            1: ("pehla", "pehli", "पहला"), 2: ("dusra", "doosra", "dusri", "दूसरा"),
            3: ("teesra", "tisra", "तीसरा"),
        }.items() if any(re.search(rf"\b{re.escape(name)}\b", normalized) for name in names)
    }
    aliases = set(re.findall(r"\b(?:o[1-3]|l(?:[1-9]|1\d|20))\b", normalized))
    codes = set(re.findall(r"\bd\d{4}\b", normalized))
    return ordinals, aliases, codes


def _literal_target_grounded(target, text: str, ctx: ImmutableTurnContext, *, operation: str, swap_part: bool = False) -> bool:
    """Verify exact selector semantics; P3 separately proves action/polarity."""
    if target.kind == "unresolved":
        return True
    quote = target.evidence.quote
    # Swap may mention both source and replacement; validate each role's
    # selected evidence independently, and let P3 prove the compound grammar.
    scope = quote if swap_part else text
    if re.search(r"\b(?:not|never|don t|do not|nahi|nahin|mat)\b", _norm_text(scope)):
        return False
    ordinals, aliases, codes = _literal_selectors(scope)
    quote_ordinals, quote_aliases, quote_codes = _literal_selectors(quote)
    line_target = target.kind in ("single_own_line", "named_own_line") or operation != "add"
    if target.kind == "explicit_code":
        code = target.code.casefold()
        return codes == {code} and code in quote_codes and not aliases and not ordinals
    if target.kind == "displayed_ordinal":
        alias = ("l" if line_target else "o") + str(target.ordinal)
        # A named ordinal or exact matching displayed alias is sufficient;
        # two contradictory selectors can never authorize a choice.
        return (
            (ordinals == {target.ordinal} or aliases == {alias})
            and ordinals <= {target.ordinal} and aliases <= {alias}
            and not codes
            and (target.ordinal in quote_ordinals or alias in quote_aliases)
        )
    if target.kind == "single_own_line":
        alias = target.alias.casefold()
        index = int(alias[1:])
        if aliases or ordinals or codes:
            return not codes and aliases <= {alias} and ordinals <= {index} and (
                alias in quote_aliases or index in quote_ordinals
            )
        return len(ctx.visible_own_lines) == 1 and bool(
            re.search(r"\b(?:it|this|that|one|isko|iski|ek aur|ise|yeh|ye|woh|usko)\b", _norm_text(quote))
        )
    if target.kind in ("named_dish", "named_own_line"):
        name = _norm_text(target.name)
        if not re.search(rf"\b{re.escape(name)}\b", _norm_text(quote)):
            return False
        alias = getattr(target, "alias", None)
        if codes or ordinals or (aliases and (alias is None or aliases != {alias.casefold()})):
            return False
        if alias is not None and (alias.casefold() not in aliases or alias.casefold() not in quote_aliases):
            return False
        visible = ctx.visible_own_lines if line_target else ctx.visible_options
        for item in visible:
            other = _norm_base(item.label)
            if other != name and name not in other and other not in name and re.search(
                rf"\b{re.escape(other)}\b", _norm_text(scope),
            ):
                return False
        return True
    if target.kind == "current_single_result":
        # An explicit dish code or competing ordinal cannot be transformed
        # into a generic reference. A simple deictic is still resolved normally.
        return not (ordinals or aliases or codes) and bool(
            re.search(r"\b(?:it|this|that|one|them|isko|ise|yeh|ye|woh|usko)\b", _norm_text(quote))
        )
    return False


def _line_matches(ctx: ImmutableTurnContext, target):
    lines = ctx.visible_own_lines
    if target.kind == "single_own_line":
        return [item for item in lines if item.alias == target.alias]
    if target.kind in ("named_own_line", "named_dish"):
        name = _norm_text(target.name)
        alias = getattr(target, "alias", None)
        venue = getattr(target, "venue", None)
        variant = getattr(target, "variant", None)
        matches = []
        for item in lines:
            if alias is not None and item.alias != alias:
                continue
            if name not in {
                _norm_text(item.label),
                _norm_base(item.label),
                item.dish_id.casefold(),
            }:
                continue
            if venue is not None and (
                item.restaurant is None or _norm_text(item.restaurant) != _norm_text(venue)
            ):
                continue
            if variant is not None and (
                item.variant is None or _norm_text(item.variant) != _norm_text(variant)
            ):
                continue
            matches.append(item)
        return matches
    if target.kind == "explicit_code":
        return [item for item in lines if item.dish_id == target.code]
    if target.kind == "displayed_ordinal":
        alias = f"L{target.ordinal}"
        return [item for item in lines if item.alias == alias]
    return []


def _resolve_line_target(ctx: ImmutableTurnContext, target, act, *, operation, quantity) -> _TargetResult:
    if target.kind == "unresolved":
        return _TargetResult(resolution=_clarify("missing_target", required_field="target"))
    if target.kind in ("current_single_result", "named_dish"):
        if target.kind == "current_single_result":
            card = _resolve_card_target(ctx, target, act, operation=operation, quantity=quantity)
            if card.resolution is not None:
                return card
            dish_id = card.target["dish_id"]
            matching = [item for item in ctx.visible_own_lines if item.dish_id == dish_id]
        else:
            matching = _line_matches(ctx, target)
    elif target.kind in ("single_own_line", "named_own_line", "explicit_code", "displayed_ordinal"):
        matching = _line_matches(ctx, target)
    else:
        matching = []
    if not matching:
        if not ctx.visible_own_lines:
            return _TargetResult(resolution=_clarify("no_current_lines", required_field="line"))
        if target.kind in ("single_own_line", "displayed_ordinal"):
            return _TargetResult(resolution=_clarify("target_out_of_range", required_field="line"))
        return _TargetResult(resolution=_clarify("no_eligible_line", required_field="line"))
    if len(matching) == 1:
        return _TargetResult(target=_line_target(matching[0]))
    return _TargetResult(resolution=_line_ambiguous_question(
        ctx, act, original_intent=operation, quantity=quantity,
        reason="ambiguous_multiple_lines", items=matching,
    ))


def _quantity_fields(act):
    if act.kind == "add":
        return (act.count.value if act.count is not None else None), None
    if act.kind in ("set_total", "increment", "decrement"):
        value = act.count.value if act.kind == "set_total" else act.delta.value
        return value, None
    if act.kind == "multiply":
        return None, act.factor.value
    return None, None


def _resolve_action(act, ctx: ImmutableTurnContext) -> Resolution:
    operation = act.kind
    quantity, factor = _quantity_fields(act)
    target = act.target
    if target.kind == "unresolved":
        return _clarify("missing_target", required_field="target")
    if operation == "add":
        if target.kind in ("single_own_line", "named_own_line"):
            result = _resolve_line_target(ctx, target, act, operation=operation, quantity=quantity)
        else:
            result = _resolve_card_target(ctx, target, act, operation=operation, quantity=quantity)
    elif operation in ("set_total", "increment", "decrement", "multiply", "remove"):
        result = _resolve_line_target(ctx, target, act, operation=operation, quantity=quantity)
    elif operation == "swap":
        left = _resolve_line_target(ctx, target, act, operation=operation, quantity=None)
        if left.resolution is not None:
            return left.resolution
        right = _resolve_card_target(ctx, act.replacement, act, operation="add", quantity=None)
        if right.resolution is not None:
            return right.resolution
        source = ctx.result_set if right.target.get("source") == "result" else None
        if right.target.get("source") == "result" and ctx.result_set is None:
            return _clarify("no_current_result", required_field="card")
        return _would_mutate(
            ctx,
            operation="swap",
            target_dish_id=left.target["dish_id"],
            target_line_id=left.target["line_id"],
            replacement_dish_id=right.target["dish_id"],
            preconditions=_line_preconditions(),
            source=source,
            selected_evidence=_act_evidence(act),
        )
    else:
        return _reject("unsupported_action")
    if result.resolution is not None:
        return result.resolution
    chosen = result.target
    source = ctx.result_set if chosen["source"] == "result" else None
    preconditions = (
        _card_preconditions(ctx, explicit=chosen["source"] == "explicit")
        if chosen["source"] in ("result", "explicit")
        else _line_preconditions()
    )
    if chosen["source"] == "result" and ctx.result_set is None:
        return _clarify("no_current_result", required_field="card")
    return _would_mutate(
        ctx,
        operation=operation,
        target_dish_id=chosen["dish_id"],
        target_line_id=chosen["line_id"],
        quantity=quantity,
        factor=factor,
        preconditions=preconditions,
        source=source,
        selected_evidence=_act_evidence(act),
    )


# ---------------------------------------------------------------------------
# Pending question handlers


def _read_plan_from_offer(offer: ReadOfferV2, ctx: ImmutableTurnContext) -> Resolution:
    if offer.browse_task is not None:
        browse = offer.browse_task
    else:
        spend = offer.browse_spend
        browse = BrowseState(
            query=offer.query,
            cuisine=offer.cuisine,
            restaurant=offer.restaurant,
            quantity=offer.quantity,
            min_spice=offer.min_spice,
            max_spice=offer.max_spice,
            spend=spend if offer.purpose == "browse" else None,
            money=(
                BrowseMoney(maximum=spend)
                if spend is not None and offer.purpose == "browse"
                else None
            ),
            add_on=offer.purpose == "additional",
        )
    return _resolution(
        ReadPlanDecision(
            reason="read_offer_accepted",
            browse=browse,
            purpose=offer.purpose,
            limit=offer.limit,
            available=offer.available,
            browse_spend=offer.browse_spend,
            quantity=offer.quantity,
            allow_other_dish=offer.allow_other_dish,
        ),
        pending_action="consume",
        browse=browse,
        retire_result_set=True,
    )


def _pending_answer(act, ctx: ImmutableTurnContext) -> Resolution:
    question = ctx.pending
    decision = act.decision
    if question is None:
        if ctx.pending_issue is not None:
            return _clarify(
                _pending_issue_reason(ctx.pending_issue),
                pending_action="clear",
                retire_result_set=True,
                clear_focus=True,
            )
        return _clarify("no_active_question")
    if isinstance(question, ReadOfferV2):
        if decision == "accept":
            return _read_plan_from_offer(question, ctx)
        if decision == "decline":
            return _ack(
                "decline", "pending_declined",
                pending_action="clear", browse_action="clear",
                retire_result_set=True, clear_focus=True,
            )
        return _clarify("pending_unclear", pending_action="keep")
    if isinstance(question, (BudgetQuestionV2, CheckoutFirstV2, CheckoutSecondV2)):
        if decision == "accept":
            return _would_mutate(
                ctx,
                operation="legacy_pending_answer",
                reason="pending_accepted_legacy",
                status="blocked",
                blocked_reason="legacy_capability_authority_required",
                preconditions=("current_scope", "legacy_capability_validation"),
                pending_action="keep",
                retire_result_set=False,
            )
        if decision == "decline":
            return _ack(
                "decline", "pending_declined",
                pending_action="clear", browse_action="clear",
                retire_result_set=True, clear_focus=True,
            )
        return _clarify("pending_unclear", pending_action="keep")
    if isinstance(question, (QuantityQuestionV2, SwapQuestionV2)):
        if decision == "decline":
            return _ack(
                "decline", "pending_declined",
                pending_action="clear", browse_action="clear",
                retire_result_set=True, clear_focus=True,
            )
        return _clarify(
            "pending_needs_explicit_choice",
            required_field="line",
            pending_action="keep",
        )
    # New inert nonfinancial v3 clarification.
    if decision == "decline":
        return _ack(
            "decline", "pending_declined",
            pending_action="clear", browse_action="clear",
            retire_result_set=True, clear_focus=True,
        )
    if decision == "accept":
        if question.kind == "confirm_clear_own":
            return _would_mutate(
                ctx,
                operation="clear_own",
                reason="action_blocked",
                status="blocked",
                blocked_reason="clear_own_not_enabled",
                preconditions=_clear_preconditions(),
                pending_action="consume",
            )
        return _reask(
            ctx,
            question,
            reason="pending_answer_wrong_field",
            required_field=question.requested_field,
        )
    reason = "pending_unclear" if decision == "unclear" else "pending_answer_needs_value"
    return _reask(
        ctx,
        question,
        reason=reason,
        required_field=question.requested_field,
    )


def _match_card_candidate(candidates, target):
    if target.kind == "displayed_ordinal":
        alias = f"O{target.ordinal}"
        return [c for c in candidates if c.alias == alias]
    if target.kind == "current_single_result":
        return list(candidates)
    if target.kind == "named_dish":
        name = _norm_text(target.name)
        matches = []
        for item in candidates:
            if name not in {_norm_text(item.label), _norm_base(item.label)}:
                continue
            if target.venue is not None and _norm_text(target.venue) != _norm_text(item.restaurant):
                continue
            if target.variant is not None and (
                item.variant is None or _norm_text(target.variant) != _norm_text(item.variant)
            ):
                continue
            matches.append(item)
        return matches
    if target.kind == "explicit_code":
        return [c for c in candidates if c.private_id == target.code]
    return []


def _answer_which_card(act, ctx: ImmutableTurnContext, question: ClarificationQuestionV3) -> Resolution:
    quantity, factor = _quantity_fields(act)
    operation = act.kind
    matches = _match_card_candidate(question.candidates, act.target)
    if not matches:
        if act.target.kind == "displayed_ordinal":
            return _reask(
                ctx, question,
                reason="target_out_of_range",
                required_field="card",
            )
        return _reask(
            ctx, question,
            reason="no_eligible_card",
            required_field="card",
        )
    if len(matches) > 1:
        return _reask(
            ctx, question,
            reason="ambiguous_multiple_cards",
            required_field="card",
        )
    chosen = matches[0]
    origin = question.origin_result
    inherited_quantity = (
        question.fields.quantity
        if operation == question.original_intent
        and operation in ("add", "set_total", "increment", "decrement", "multiply")
        else None
    )
    return _would_mutate(
        ctx,
        operation=operation,
        target_dish_id=chosen.private_id,
        quantity=quantity if quantity is not None else inherited_quantity,
        factor=factor,
        preconditions=_card_preconditions(ctx),
        source=origin,
        selected_evidence=_act_evidence(act),
        pending_action="consume",
    )


def _match_line_candidate(candidates, target):
    if target.kind == "single_own_line":
        return [c for c in candidates if c.alias == target.alias]
    if target.kind == "displayed_ordinal":
        alias = f"L{target.ordinal}"
        return [c for c in candidates if c.alias == alias]
    if target.kind in ("named_own_line", "named_dish"):
        name = _norm_text(target.name)
        alias = getattr(target, "alias", None)
        venue = getattr(target, "venue", None)
        variant = getattr(target, "variant", None)
        matches = []
        for item in candidates:
            if alias is not None and item.alias != alias:
                continue
            if name not in {
                _norm_text(item.label),
                _norm_base(item.label),
                item.dish_id.casefold(),
            }:
                continue
            if venue is not None and (item.restaurant is None or _norm_text(venue) != _norm_text(item.restaurant)):
                continue
            if variant is not None and (item.variant is None or _norm_text(variant) != _norm_text(item.variant)):
                continue
            matches.append(item)
        return matches
    if target.kind == "explicit_code":
        return [c for c in candidates if c.dish_id == target.code]
    if target.kind == "current_single_result":
        return list(candidates)
    return []


def _answer_which_line(act, ctx: ImmutableTurnContext, question: ClarificationQuestionV3) -> Resolution:
    quantity, factor = _quantity_fields(act)
    operation = act.kind
    matches = _match_line_candidate(question.candidates, act.target)
    if not matches:
        if act.target.kind in ("single_own_line", "displayed_ordinal"):
            return _reask(ctx, question, reason="target_out_of_range", required_field="line")
        return _reask(ctx, question, reason="no_eligible_line", required_field="line")
    if len(matches) > 1:
        return _reask(ctx, question, reason="ambiguous_multiple_lines", required_field="line")
    chosen = matches[0]
    inherited_quantity = (
        question.fields.quantity
        if operation == question.original_intent
        and operation in ("add", "set_total", "increment", "decrement", "multiply")
        else None
    )
    return _would_mutate(
        ctx,
        operation=operation,
        target_dish_id=chosen.dish_id,
        target_line_id=chosen.private_id,
        quantity=quantity if quantity is not None else inherited_quantity,
        factor=factor,
        preconditions=_line_preconditions(),
        selected_evidence=_act_evidence(act),
        pending_action="consume",
    )


def _norm_budget_change(change):
    return change if change in ("set", "raise_by", "lower_by") else None


def _answer_budget_pending(act, ctx: ImmutableTurnContext, question: ClarificationQuestionV3, original_text: str) -> Resolution:
    if not question.proof_chain:
        return _clarify("stale_invalid_state", pending_action="clear")
    literal_scope, literal_change, literal_amount = literal_budget_claims(original_text)
    scope = literal_scope or question.fields.budget_scope
    change = literal_change or question.fields.budget_change
    amount = literal_amount if literal_amount is not None else question.fields.budget_amount
    proposed_scope = getattr(act, "scope", "unspecified")
    proposed_scope = proposed_scope if proposed_scope != "unspecified" else None
    proposed_change = _norm_budget_change(getattr(act, "change", None))
    proposed_amount = act.amount.value if getattr(act, "amount", None) is not None else None
    if (
        (proposed_scope is not None and proposed_scope != scope)
        or (proposed_change is not None and proposed_change != change)
        or (proposed_amount is not None and proposed_amount != literal_amount)
        or (literal_scope is not None and question.fields.budget_scope is not None and literal_scope != question.fields.budget_scope)
        or (literal_change is not None and question.fields.budget_change is not None and literal_change != question.fields.budget_change)
        or (literal_amount is not None and question.fields.budget_amount is not None and literal_amount != question.fields.budget_amount)
    ):
        return _clarify("conflicting_pending_field", pending_action="keep")
    if scope is None:
        return _reask(ctx, question, reason="budget_scope_missing", required_field="budget_scope")
    if amount is None:
        if question.kind == "which_budget_amount":
            return _reask(ctx, question, reason="budget_amount_missing", required_field="budget_amount")
        evidence = list(question.field_evidence)
        if literal_scope is not None:
            evidence.append(_prov("budget_scope", f"scope={literal_scope}", "scope", ctx))
        if literal_change is not None and question.fields.budget_change is None:
            evidence.append(_prov("budget_change", f"change={literal_change}", "action", ctx))
        next_question = _make_question(
            ctx, kind="which_budget_amount", requested_field="budget_amount",
            original_intent="budget_change", fields=PartialFields(budget_scope=scope, budget_change=change),
            field_evidence=_merge_prov([], evidence), source_frame=question.source_frame or ctx.browse_context,
            history_epoch=question.history_epoch, origin=question,
        )
        return _clarify("budget_amount_missing", required_field="budget_amount", question=next_question,
                        pending_action="propose", retire_result_set=True)
    if change is None:
        return _clarify("ambiguous_relative", required_field="amount")
    if scope == "browse_filter":
        result = _browse_refine_money(ctx, amount, change)
        return result.model_copy(update={"pending_action": "consume"})
    return _would_mutate(ctx, operation="budget_change", budget_scope=scope,
                         budget_change=change, budget_amount=amount,
                         preconditions=_budget_preconditions(), selected_evidence=_act_evidence(act),
                         pending_action="consume")


def _answer_quantity_pending(act, ctx: ImmutableTurnContext, question: ClarificationQuestionV3) -> Resolution:
    quantity, factor = _quantity_fields(act)
    if question.kind == "which_quantity" and quantity is None and factor is None:
        return _reask(ctx, question, reason="missing_quantity", required_field="quantity")
    if act.target.kind in ("single_own_line", "named_own_line", "named_dish", "explicit_code", "displayed_ordinal"):
        result = _resolve_line_target(ctx, act.target, act, operation=act.kind, quantity=quantity)
    else:
        result = _resolve_card_target(ctx, act.target, act, operation=act.kind, quantity=quantity)
    if result.resolution is not None:
        return result.resolution
    chosen = result.target
    source = ctx.result_set if chosen["source"] == "result" else None
    inherited_quantity = (
        question.fields.quantity
        if act.kind == question.original_intent
        and act.kind in ("add", "set_total", "increment", "decrement", "multiply")
        else None
    )
    return _would_mutate(
        ctx,
        operation=act.kind,
        target_dish_id=chosen["dish_id"],
        target_line_id=chosen["line_id"],
        quantity=quantity if quantity is not None else inherited_quantity,
        factor=factor,
        preconditions=(
            _card_preconditions(ctx) if chosen["source"] == "result"
            else _line_preconditions()
        ),
        source=source,
        selected_evidence=_act_evidence(act),
        pending_action="consume",
    )


# ---------------------------------------------------------------------------
# Public pure reducer


def resolve_state(proposal, context, original_evidence) -> Resolution:
    """Resolve one proposal against an immutable context without any effects."""
    if type(proposal) is not tt.ProposedTurnV1:
        return _reject("invalid_proposal")
    validated_proposal, failure = ti._revalidate_proposal_instance(proposal)
    if failure is not None or validated_proposal is None:
        return _reject("invalid_proposal")
    proposal = validated_proposal
    if not isinstance(context, ImmutableTurnContext):
        return _reject("invalid_context")
    try:
        context = validate_internal(ImmutableTurnContext, context)
    except Exception:  # noqa: BLE001 - malformed context fails closed
        return _reject("invalid_context")
    if (
        type(original_evidence) is not str
        or not original_evidence.strip()
        or len(original_evidence) > tt.MAX_UTTERANCE_CHARS
    ):
        return _reject("invalid_evidence")
    try:
        original_evidence.encode("utf8")
    except UnicodeEncodeError:
        return _reject("invalid_evidence")
    if not _verify_evidence(proposal, original_evidence):
        return _reject("evidence_not_grounded")
    if len(proposal.acts) != 1:
        return _reject("unsupported_compound")
    digest = hashlib.sha256(original_evidence.encode("utf8")).hexdigest()
    result = _resolve_validated(proposal, context, original_evidence)
    pending = context.pending if isinstance(context.pending, ClarificationQuestionV3) else None
    # Never treat an unsealed, imported clarification as mutation authority.
    if (pending is not None and result.pending_action == "consume"
            and isinstance(result.decision, WouldMutateDecision) and result.decision.status == "hypothetical"):
        if not pending.proof_chain:
            result = _clarify("stale_invalid_state", pending_action="clear")
        else:
            result = result.model_copy(update={"decision": result.decision.model_copy(update={
                "pending_proof": pending.field_evidence, "pending_lineage": pending.proof_chain,
            })})
    updates = {"origin": context.origin, "proposal": proposal, "utterance_digest": digest, "context_digest": context.admission_digest, "original_text": original_evidence}
    for name in ("proposed_question", "carried_question"):
        question = getattr(result, name)
        if question is None:
            continue
        chain = pending.proof_chain if pending is not None and pending.request_digest == question.request_digest else ()
        existing = tuple(field for turn in chain for field in turn.fields)
        new_fields = tuple(field for field in question.field_evidence if field not in existing)
        if not chain or new_fields or context.chat_revision > chain[-1].origin.chat_revision:
            if chain and (context.request_digest in {item.request_digest for item in chain} or context.chat_revision <= chain[-1].origin.chat_revision):
                return _clarify("stale_invalid_state", pending_action="clear").model_copy(update=updates)
            chain += (PendingProofTurn(request_digest=context.request_digest, text_digest=digest,
                                       origin=context.origin, fields=new_fields),)
        data = question.model_dump(mode="json")
        data["proof_chain"] = [turn.model_dump(mode="json") for turn in chain]
        data["proof_digest"] = pending_proof_digest(data)
        try:
            updates[name] = ClarificationQuestionV3.model_validate(data)
        except (ValueError, TypeError):
            return _clarify("stale_invalid_state", pending_action="clear").model_copy(update=updates)
    return result.model_copy(update=updates)


def _resolve_validated(proposal, context: ImmutableTurnContext, original_evidence: str) -> Resolution:
    act = proposal.acts[0]
    kind = act.kind

    if kind in (
        "safety_declaration", "safety_question", "safety_correction",
    ):
        return _reject("policy_owned_action")

    if kind == "pending_answer":
        if (act.decision == "fill_slot" and isinstance(context.pending, ClarificationQuestionV3)
                and context.pending.kind in ("which_budget_scope", "which_budget_amount")):
            return _answer_budget_pending(act, context, context.pending, original_evidence)
        return _pending_answer(act, context)

    if kind == "decline":
        return _ack(
            "decline", "declined",
            pending_action="clear", browse_action="clear",
            retire_result_set=True, clear_focus=True,
        )

    if kind in ("greeting", "acknowledge"):
        sensitive = isinstance(act, tt.AcknowledgeAct) and (
            isinstance(context.pending, (BudgetQuestionV2, CheckoutFirstV2, CheckoutSecondV2))
            or (
                isinstance(context.pending, ClarificationQuestionV3)
                and context.pending.kind == "confirm_clear_own"
            )
        )
        pending_action = "clear" if sensitive or context.pending_issue else "keep"
        result = _ack(
            "greeting" if kind == "greeting" else "acknowledge",
            "greeting" if kind == "greeting" else "acknowledged",
            pending_action=pending_action,
            retire_result_set=True,
        )
        if (
            pending_action == "keep"
            and isinstance(context.pending, ClarificationQuestionV3)
        ):
            result = result.model_copy(update={
                "carried_question": context.pending.model_copy(update={
                    "lineage_revision": context.chat_revision,
                    "proof_chain": (),
                    "proof_digest": None,
                })
            })
        return result

    if kind in ("browse", "refine"):
        if context.pending_issue is not None:
            pending_issue_clear = True
        else:
            pending_issue_clear = False
        if kind == "browse":
            result = _resolve_browse_act(act, context, original_evidence)
        else:
            result = _resolve_refine_act(act, context)
        # The proposal language is presentation-only. A fresh Hindi or mixed
        # turn should not be reset to English, and an English refinement can
        # switch the reply language without dropping inherited search slots.
        # An undetermined proposal leaves the established/default language.
        if result.decision.kind == "read_plan" and proposal.language != "und":
            language = "hi" if proposal.language in ("hi", "mixed") else "en"
            browse = result.proposed_browse.model_copy(update={"language": language})
            result = result.model_copy(update={
                "decision": result.decision.model_copy(update={"browse": browse}),
                "proposed_browse": browse,
            })
        if pending_issue_clear:
            result = result.model_copy(update={"pending_action": "clear"})
        return result

    if kind == "read_history":
        if not context.memory_enabled:
            return _clarify(
                "memory_disabled",
                pending_action="clear" if context.pending_issue else "keep",
                retire_result_set=True,
            )
        base = context.browse_context or BrowseState()
        data = base.model_dump(mode="json")
        if act.scope != "unspecified":
            data["history_mode"] = act.scope
        browse = BrowseState.model_validate(data)
        return _resolution(
            ReadPlanDecision(reason="read_history", browse=browse),
            browse=browse,
            pending_action="clear" if context.pending is not None or context.pending_issue else "keep",
            retire_result_set=True,
        )

    if kind in ("read_cart", "review_request"):
        return _ack(
            "noop", "legacy_read_route",
            pending_action="clear" if context.pending_issue else "keep",
        )

    if kind == "unsupported":
        reason_map = {
            "ambiguous": ("ambiguous_reference", None),
            "outside_domain": ("unsupported_action", None),
            "missing_target": ("missing_target", "target"),
            "unsupported_relative": ("ambiguous_relative", "amount"),
            "invalid_scope": ("target_invalid", "scope"),
        }
        reason, field = reason_map.get(act.reason, ("unsupported_action", None))
        if act.reason == "outside_domain":
            return _reject(reason)
        return _clarify(reason, required_field=field)

    if kind == "budget_change":
        if isinstance(context.pending, ClarificationQuestionV3) and context.pending.kind in (
            "which_budget_scope", "which_budget_amount",
        ):
            return _answer_budget_pending(act, context, context.pending, original_evidence)
        pending_action = "clear" if context.pending is not None or context.pending_issue else "keep"
        literal_scope, change, amount = literal_budget_claims(original_evidence)
        scope = literal_scope or "unspecified"
        if (
            (act.scope != "unspecified" and act.scope != scope)
            or (_norm_budget_change(act.change) is not None and _norm_budget_change(act.change) != change)
            or (act.amount is not None and act.amount.value != amount)
        ):
            return _clarify("conflicting_pending_field", pending_action=pending_action)
        if change is None:
            return _clarify("ambiguous_relative", required_field="amount", pending_action=pending_action)
        if scope == "browse_filter":
            if amount is None:
                return _clarify(
                    "budget_amount_missing",
                    required_field="amount",
                    pending_action=pending_action,
                )
            return _browse_refine_money(context, amount, change or "set")
        evidence = [
            _prov("action", "action=budget_change", act.action_evidence.role, context),
        ]
        if change is not None:
            evidence.append(_prov("budget_change", f"change={change}", "action", context))
        if amount is not None:
            evidence.append(_prov(
                "budget_amount", f"amount={amount}", "money", context
            ))
        if scope == "unspecified":
            question = _make_question(
                context,
                kind="which_budget_scope",
                requested_field="budget_scope",
                original_intent="budget_change",
                fields=PartialFields(budget_change=change, budget_amount=amount),
                field_evidence=evidence,
                source_frame=context.browse_context,
            )
            return _clarify(
                "budget_scope_missing",
                required_field="budget_scope",
                question=question,
                pending_action="propose",
                retire_result_set=True,
            )
        if amount is None:
            evidence.append(_prov("budget_scope", f"scope={scope}", "scope", context))
            question = _make_question(
                context,
                kind="which_budget_amount",
                requested_field="budget_amount",
                original_intent="budget_change",
                fields=PartialFields(
                    budget_scope=scope,
                    budget_change=change,
                    budget_amount=None,
                ),
                field_evidence=evidence,
                source_frame=context.browse_context,
            )
            return _clarify(
                "budget_amount_missing",
                required_field="budget_amount",
                question=question,
                pending_action="propose",
                retire_result_set=True,
            )
        return _would_mutate(
            context,
            operation="budget_change",
            budget_scope=scope,
            budget_change=change or "unspecified",
            budget_amount=amount,
            preconditions=_budget_preconditions(),
            selected_evidence=_act_evidence(act),
            pending_action=pending_action,
        )

    if kind == "clear_own":
        if isinstance(context.pending, ClarificationQuestionV3) and context.pending.kind == "confirm_clear_own":
            return _clarify(
                "clear_own_confirmation_required",
                required_field="confirmation",
                pending_action="keep",
            )
        if not context.visible_own_lines:
            return _clarify("no_current_lines", required_field="line")
        candidates = _line_candidates(context)
        evidence = [
            _prov("action", "action=clear_own", act.action_evidence.role, context),
        ]
        question = _make_question(
            context,
            kind="confirm_clear_own",
            requested_field="confirmation",
            original_intent="clear_own",
            fields=PartialFields(),
            field_evidence=evidence,
            candidates=candidates,
            source_frame=context.browse_context,
        )
        return _clarify(
            "clear_own_confirmation_required",
            required_field="confirmation",
            question=question,
            pending_action="propose",
            retire_result_set=True,
        )

    if kind in ("add", "set_total", "increment", "decrement", "multiply", "remove", "swap"):
        target = getattr(act, "target", None)
        if not _literal_target_grounded(target, original_evidence, context, operation=kind, swap_part=kind == "swap"):
            reason = "ambiguous_multiple_lines" if target.kind in ("single_own_line", "named_own_line") else "target_invalid"
            return _clarify(reason, required_field="target")
        if kind == "swap" and not _literal_target_grounded(
            act.replacement, original_evidence, context, operation="add", swap_part=True,
        ):
            return _clarify("target_invalid", required_field="target")
        for field in ("venue", "variant"):
            value = getattr(target, field, None)
            if value and not re.search(rf"\b{re.escape(_norm_text(value))}\b", _norm_text(original_evidence)):
                question = context.pending
                candidates = question.candidates if isinstance(question, ClarificationQuestionV3) and question.proof_chain else ()
                if not candidates or any(
                    getattr(candidate, "restaurant" if field == "venue" else "variant", None) is None
                    or _norm_text(getattr(candidate, "restaurant" if field == "venue" else "variant")) != _norm_text(value)
                    for candidate in candidates
                ):
                    return _clarify("target_invalid", required_field="target")
        if isinstance(context.pending, ClarificationQuestionV3):
            same_intent = context.pending.original_intent == kind
            if same_intent and context.pending.kind == "which_card" and kind != "swap":
                return _answer_which_card(act, context, context.pending)
            if same_intent and context.pending.kind == "which_owned_line" and kind != "swap":
                return _answer_which_line(act, context, context.pending)
            if context.pending.kind in ("which_quantity", "which_quantity_operation") and (
                context.pending.original_intent == kind
                or context.pending.kind == "which_quantity_operation"
            ):
                return _answer_quantity_pending(act, context, context.pending)
        result = _resolve_action(act, context)
        if (
            (context.pending is not None or context.pending_issue is not None)
            and result.pending_action == "keep"
        ):
            # Explicit unrelated action retires the old exact question.
            result = result.model_copy(update={"pending_action": "clear"})
        return result

    return _reject("unsupported_action")
