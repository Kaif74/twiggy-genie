"""Versioned, pure model-facing contract for Twiggy Genie interpreted turns.

Nothing in this module executes a tool, authorizes a write, changes provider
configuration, or persists state. The types here are a bounded proposal only;
server-owned state and policy remain authoritative in existing modules.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = 1
FIXTURE_VERSION = 1
CONTRACT_NAME = "twiggy.genie.turn"
TOOL_NAME = "propose_turn"

MAX_UTTERANCE_CHARS = 800
MAX_QUOTE_CHARS = 160
MAX_MONEY = 1_000_000
MIN_AND_MAX_COUNT = (1, 100)
MIN_AND_MAX_FACTOR = (2, 100)

Language = Literal["en", "hi", "mixed", "und"]
EvidenceRole = Literal[
    "action",
    "subject",
    "target",
    "quantity",
    "money",
    "time",
    "rating",
    "scope",
    "negation",
    "ack",
    "correction",
]
MoneyScope = Literal["total", "unit", "remaining"]
Diet = Literal["veg", "nonveg", "eggetarian", "jain"]
SafetySubject = Literal[
    "ingredient",
    "diet",
    "allergen",
    "dietary_restriction",
    "cross_contact",
]
SafetyStance = Literal["avoid", "include", "unspecified"]
UnsupportedReason = Literal[
    "ambiguous",
    "outside_domain",
    "missing_target",
    "unsupported_relative",
    "invalid_scope",
]
PendingAnswerDecision = Literal["accept", "decline", "fill_slot", "unclear"]
BudgetScope = Literal[
    "order_hard_cap",
    "saved_profile",
    "group_limit",
    "browse_filter",
    "unspecified",
]
BudgetChange = Literal["set", "raise_by", "lower_by", "unspecified"]
RankingMode = Literal["default", "cheapest", "highest_rating", "fastest"]
HistoryScope = Literal["usual", "last", "untried", "favorite", "unspecified"]

OptionAlias = str
LineAlias = str
DishCode = str
OPTION_ALIAS_RE = r"^O[1-3]$"
LINE_ALIAS_RE = r"^L(?:[1-9]|1\d|20)$"
DISH_CODE_RE = r"^D\d{4}$"
PendingKind = Literal[
    "which_card",
    "which_owned_line",
    "which_quantity",
    "which_quantity_operation",
    "which_budget_scope",
    "which_budget_amount",
    "confirm_clear_own",
]
BrowseSlot = Literal[
    "query",
    "money",
    "quantity",
    "duration",
    "rating",
    "diet",
    "venue",
    "ranking",
]
ProvenanceSource = Literal["explicit", "inherited"]

FailureCode = Literal[
    "invalid_input",
    "configuration",
    "timeout",
    "provider_auth",
    "provider_rate_limited",
    "provider_bad_request",
    "provider_unavailable",
    "provider_http_error",
    "adapter_error",
    "replay_miss",
    "empty_output",
    "malformed_json",
    "trailing_json",
    "duplicate_key",
    "non_finite_number",
    "nesting_too_deep",
    "invalid_encoding",
    "non_object_json",
    "oversized_output",
    "invalid_proposal",
    "invalid_schema_version",
    "wrong_function",
    "multiple_tool_calls",
    "missing_arguments",
    "invalid_arguments",
    "invalid_response",
    "no_tool_call",
    "refusal",
    "truncated_output",
    "evidence_not_grounded",
]
FailureStage = Literal[
    "input",
    "config",
    "transport",
    "decode",
    "validation",
    "evidence",
    "adapter",
    "replay",
]


def _safe_text(value: str, *, allow_blank: bool = False) -> str:
    if not allow_blank and not value.strip():
        raise ValueError("Text must not be blank.")
    for ch in value:
        if ch == "\x00" or unicodedata.category(ch) in {"Cc", "Cs"}:
            raise ValueError("Text contains unsupported control characters.")
    return value


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False,
    )


class Evidence(StrictModel):
    quote: str = Field(min_length=1, max_length=MAX_QUOTE_CHARS)
    role: EvidenceRole
    occurrence: int | None = Field(default=None, ge=0, le=1000)

    @field_validator("quote")
    @classmethod
    def _valid_quote(cls, value: str) -> str:
        return _safe_text(value)


class InterpretationFailure(StrictModel):
    code: FailureCode
    stage: FailureStage
    http_status: int | None = Field(default=None, ge=100, le=599)
    message: str = Field(min_length=1, max_length=200)

    @field_validator("message")
    @classmethod
    def _safe_message(cls, value: str) -> str:
        return _safe_text(value)


class Keep(StrictModel):
    kind: Literal["keep"] = "keep"


class Clear(StrictModel):
    kind: Literal["clear"] = "clear"
    evidence: Evidence


class MoneyAmount(StrictModel):
    value: int = Field(ge=0, le=MAX_MONEY)
    currency: Literal["INR"] = "INR"


class MoneyConstraint(StrictModel):
    currency: Literal["INR"] = "INR"
    minimum: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    maximum: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    minimum_inclusive: bool = True
    maximum_inclusive: bool = True
    scope: MoneyScope = "total"

    @model_validator(mode="after")
    def _bounds(self):
        if self.minimum is None and self.maximum is None:
            raise ValueError("At least one money bound is required.")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("The minimum exceeds the maximum.")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum == self.maximum
            and not (self.minimum_inclusive and self.maximum_inclusive)
        ):
            raise ValueError("An equal strict bound is empty.")
        if self.maximum == 0 and not self.maximum_inclusive:
            raise ValueError("A strict zero maximum is empty.")
        if (
            self.minimum == MAX_MONEY
            and not self.minimum_inclusive
        ):
            raise ValueError("A strict maximum-domain lower bound is empty.")
        return self


class RatingConstraint(StrictModel):
    minimum: float | None = Field(default=None, ge=0.0, le=5.0)
    maximum: float | None = Field(default=None, ge=0.0, le=5.0)
    subject: Literal["dish", "restaurant"] | None = None

    @model_validator(mode="after")
    def _bounds(self):
        if self.minimum is None and self.maximum is None:
            raise ValueError("At least one rating bound is required.")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("The rating minimum exceeds the maximum.")
        return self


class DurationConstraint(StrictModel):
    minimum_minutes: int | None = Field(default=None, ge=0, le=1440)
    maximum_minutes: int | None = Field(default=None, ge=1, le=1440)

    @model_validator(mode="after")
    def _bounds(self):
        if self.minimum_minutes is None and self.maximum_minutes is None:
            raise ValueError("At least one duration bound is required.")
        if (
            self.minimum_minutes is not None
            and self.maximum_minutes is not None
            and self.minimum_minutes > self.maximum_minutes
        ):
            raise ValueError("The duration minimum exceeds the maximum.")
        return self


class QuantityConstraint(StrictModel):
    value: int = Field(ge=1, le=100)


class VenueConstraint(StrictModel):
    name: str = Field(min_length=1, max_length=80)

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        return _safe_text(value)


class DietConstraint(StrictModel):
    diet: Diet


class RankingConstraint(StrictModel):
    mode: RankingMode = "default"


class NamedSubject(StrictModel):
    kind: Literal["named"] = "named"
    name: str = Field(min_length=1, max_length=90)

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        return _safe_text(value)


class CategorySubject(StrictModel):
    kind: Literal["category"] = "category"
    category: str = Field(min_length=1, max_length=40)

    @field_validator("category")
    @classmethod
    def _valid_category(cls, value: str) -> str:
        return _safe_text(value)


class BroadSubject(StrictModel):
    kind: Literal["broad_availability"] = "broad_availability"


class UnresolvedSubject(StrictModel):
    kind: Literal["unresolved"] = "unresolved"


SubjectSelector = Annotated[
    NamedSubject | CategorySubject | BroadSubject | UnresolvedSubject,
    Field(discriminator="kind"),
]


class SetMoney(StrictModel):
    kind: Literal["set"] = "set"
    value: MoneyConstraint
    evidence: Evidence


class SetSubject(StrictModel):
    kind: Literal["set"] = "set"
    value: SubjectSelector
    evidence: Evidence


class SetQuantity(StrictModel):
    kind: Literal["set"] = "set"
    value: QuantityConstraint
    evidence: Evidence


class SetDuration(StrictModel):
    kind: Literal["set"] = "set"
    value: DurationConstraint
    evidence: Evidence


class SetRating(StrictModel):
    kind: Literal["set"] = "set"
    value: RatingConstraint
    evidence: Evidence


class SetVenue(StrictModel):
    kind: Literal["set"] = "set"
    value: VenueConstraint
    evidence: Evidence


class SetDiet(StrictModel):
    kind: Literal["set"] = "set"
    value: DietConstraint
    evidence: Evidence


class SetRanking(StrictModel):
    kind: Literal["set"] = "set"
    value: RankingConstraint
    evidence: Evidence


MoneyPatch = Annotated[Keep | Clear | SetMoney, Field(discriminator="kind")]
SubjectPatch = Annotated[Keep | Clear | SetSubject, Field(discriminator="kind")]
QuantityPatch = Annotated[Keep | Clear | SetQuantity, Field(discriminator="kind")]
DurationPatch = Annotated[Keep | Clear | SetDuration, Field(discriminator="kind")]
RatingPatch = Annotated[Keep | Clear | SetRating, Field(discriminator="kind")]
VenuePatch = Annotated[Keep | Clear | SetVenue, Field(discriminator="kind")]
DietPatch = Annotated[Keep | Clear | SetDiet, Field(discriminator="kind")]
RankingPatch = Annotated[Keep | Clear | SetRanking, Field(discriminator="kind")]


class BrowsePatch(StrictModel):
    money: MoneyPatch | None = None
    subject: SubjectPatch | None = None
    quantity: QuantityPatch | None = None
    duration: DurationPatch | None = None
    rating: RatingPatch | None = None
    venue: VenuePatch | None = None
    diet: DietPatch | None = None
    ranking: RankingPatch | None = None


class NamedDishTarget(StrictModel):
    kind: Literal["named_dish"] = "named_dish"
    name: str = Field(min_length=1, max_length=90)
    venue: str | None = Field(default=None, min_length=1, max_length=80)
    variant: str | None = Field(default=None, min_length=1, max_length=80)
    evidence: Evidence

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        return _safe_text(value)

    @field_validator("venue", "variant")
    @classmethod
    def _valid_optional_text(cls, value):
        return None if value is None else _safe_text(value)


class ExplicitCodeTarget(StrictModel):
    kind: Literal["explicit_code"] = "explicit_code"
    code: DishCode = Field(pattern=DISH_CODE_RE)
    evidence: Evidence


class DisplayedOrdinalTarget(StrictModel):
    kind: Literal["displayed_ordinal"] = "displayed_ordinal"
    ordinal: int = Field(ge=1, le=3)
    evidence: Evidence


class CurrentSingleResultTarget(StrictModel):
    kind: Literal["current_single_result"] = "current_single_result"
    evidence: Evidence


class SingleOwnLineTarget(StrictModel):
    kind: Literal["single_own_line"] = "single_own_line"
    alias: LineAlias = Field(pattern=LINE_ALIAS_RE)
    evidence: Evidence


class NamedOwnLineTarget(StrictModel):
    kind: Literal["named_own_line"] = "named_own_line"
    name: str = Field(min_length=1, max_length=90)
    alias: LineAlias | None = Field(default=None, pattern=LINE_ALIAS_RE)
    evidence: Evidence

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        return _safe_text(value)


class UnresolvedTarget(StrictModel):
    kind: Literal["unresolved"] = "unresolved"
    evidence: Evidence


TargetSelector = Annotated[
    NamedDishTarget
    | ExplicitCodeTarget
    | DisplayedOrdinalTarget
    | CurrentSingleResultTarget
    | SingleOwnLineTarget
    | NamedOwnLineTarget
    | UnresolvedTarget,
    Field(discriminator="kind"),
]


class ExplicitCount(StrictModel):
    value: int = Field(ge=1, le=100)
    evidence: Evidence


class FactorCount(StrictModel):
    value: int = Field(ge=2, le=100)
    evidence: Evidence


class BrowseAct(StrictModel):
    kind: Literal["browse"] = "browse"
    subject: SubjectSelector
    patches: BrowsePatch = Field(default_factory=BrowsePatch)
    evidence: Evidence


class RefineAct(StrictModel):
    kind: Literal["refine"] = "refine"
    patches: BrowsePatch
    evidence: Evidence

    @model_validator(mode="after")
    def _non_empty_patches(self):
        if all(
            getattr(self.patches, name) is None
            for name in BrowsePatch.model_fields
        ):
            raise ValueError("A refinement requires at least one patch.")
        return self


class GreetingAct(StrictModel):
    kind: Literal["greeting"] = "greeting"
    evidence: Evidence


class AcknowledgeAct(StrictModel):
    kind: Literal["acknowledge"] = "acknowledge"
    evidence: Evidence


class DeclineAct(StrictModel):
    kind: Literal["decline"] = "decline"
    evidence: Evidence


class UnsupportedAct(StrictModel):
    kind: Literal["unsupported"] = "unsupported"
    reason: UnsupportedReason
    evidence: Evidence


class ReadCartAct(StrictModel):
    kind: Literal["read_cart"] = "read_cart"
    evidence: Evidence


class ReadHistoryAct(StrictModel):
    kind: Literal["read_history"] = "read_history"
    scope: HistoryScope = "unspecified"
    evidence: Evidence


class SafetyDeclarationAct(StrictModel):
    kind: Literal["safety_declaration"] = "safety_declaration"
    subject: SafetySubject
    value: str = Field(min_length=1, max_length=80)
    stance: SafetyStance = "unspecified"
    evidence: Evidence

    @field_validator("value")
    @classmethod
    def _valid_value(cls, value: str) -> str:
        return _safe_text(value)


class SafetyQuestionAct(StrictModel):
    kind: Literal["safety_question"] = "safety_question"
    subject: SafetySubject
    value: str = Field(min_length=1, max_length=80)
    evidence: Evidence

    @field_validator("value")
    @classmethod
    def _valid_value(cls, value: str) -> str:
        return _safe_text(value)


class SafetyCorrectionAct(StrictModel):
    kind: Literal["safety_correction"] = "safety_correction"
    subject: SafetySubject
    value: str = Field(min_length=1, max_length=80)
    stance: SafetyStance = "unspecified"
    evidence: Evidence

    @field_validator("value")
    @classmethod
    def _valid_value(cls, value: str) -> str:
        return _safe_text(value)


class AddAct(StrictModel):
    kind: Literal["add"] = "add"
    target: TargetSelector
    count: ExplicitCount | None = None
    action_evidence: Evidence


class SetTotalAct(StrictModel):
    kind: Literal["set_total"] = "set_total"
    target: TargetSelector
    count: ExplicitCount
    action_evidence: Evidence


class IncrementAct(StrictModel):
    kind: Literal["increment"] = "increment"
    target: TargetSelector
    delta: ExplicitCount
    action_evidence: Evidence


class DecrementAct(StrictModel):
    kind: Literal["decrement"] = "decrement"
    target: TargetSelector
    delta: ExplicitCount
    action_evidence: Evidence


class MultiplyAct(StrictModel):
    kind: Literal["multiply"] = "multiply"
    target: TargetSelector
    factor: FactorCount
    action_evidence: Evidence


class RemoveAct(StrictModel):
    kind: Literal["remove"] = "remove"
    target: TargetSelector
    action_evidence: Evidence


class SwapAct(StrictModel):
    kind: Literal["swap"] = "swap"
    target: TargetSelector
    replacement: TargetSelector
    action_evidence: Evidence


class ClearOwnAct(StrictModel):
    kind: Literal["clear_own"] = "clear_own"
    action_evidence: Evidence


class BudgetChangeAct(StrictModel):
    kind: Literal["budget_change"] = "budget_change"
    scope: BudgetScope
    change: BudgetChange
    amount: MoneyAmount | None = None
    amount_evidence: Evidence | None = None
    action_evidence: Evidence

    @model_validator(mode="after")
    def _paired_amount_evidence(self):
        if (self.amount is None) != (self.amount_evidence is None):
            raise ValueError("Amount and amount evidence must be provided together.")
        return self


class ReviewRequestAct(StrictModel):
    kind: Literal["review_request"] = "review_request"
    evidence: Evidence


class PendingAnswerAct(StrictModel):
    kind: Literal["pending_answer"] = "pending_answer"
    decision: PendingAnswerDecision
    evidence: Evidence


ProposedAct = Annotated[
    BrowseAct
    | RefineAct
    | GreetingAct
    | AcknowledgeAct
    | DeclineAct
    | UnsupportedAct
    | ReadCartAct
    | ReadHistoryAct
    | SafetyDeclarationAct
    | SafetyQuestionAct
    | SafetyCorrectionAct
    | AddAct
    | SetTotalAct
    | IncrementAct
    | DecrementAct
    | MultiplyAct
    | RemoveAct
    | SwapAct
    | ClearOwnAct
    | BudgetChangeAct
    | ReviewRequestAct
    | PendingAnswerAct,
    Field(discriminator="kind"),
]


class ProposedTurnV1(StrictModel):
    schema_version: Literal[1]
    language: Language
    acts: list[ProposedAct] = Field(min_length=1, max_length=3)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _exact_schema_version(cls, value):
        if type(value) is not int or value != SCHEMA_VERSION:
            raise ValueError("schema_version must be the exact integer 1")
        return value


class SlotProvenance(StrictModel):
    slot: BrowseSlot
    source: ProvenanceSource


class BrowseContext(StrictModel):
    query: str = Field(default="", max_length=90)
    money: MoneyConstraint | None = None
    quantity: int | None = Field(default=None, ge=1, le=100)
    duration: DurationConstraint | None = None
    rating: RatingConstraint | None = None
    diet: Diet | None = None
    venue: str | None = Field(default=None, min_length=1, max_length=80)
    ranking: RankingConstraint | None = None
    provenance: list[SlotProvenance] = Field(default_factory=list, max_length=8)

    @field_validator("query")
    @classmethod
    def _valid_query(cls, value: str) -> str:
        return _safe_text(value, allow_blank=True)

    @field_validator("venue")
    @classmethod
    def _valid_venue(cls, value):
        return None if value is None else _safe_text(value)

    @model_validator(mode="after")
    def _unique_provenance(self):
        slots = [entry.slot for entry in self.provenance]
        if len(slots) != len(set(slots)):
            raise ValueError("Provenance slots must be unique.")
        return self


class VisibleOption(StrictModel):
    alias: OptionAlias = Field(pattern=OPTION_ALIAS_RE)
    label: str = Field(min_length=1, max_length=90)
    restaurant: str = Field(min_length=1, max_length=80)
    unit_price: int = Field(ge=0, le=MAX_MONEY)
    eta_minutes: int = Field(ge=1, le=1440)
    quantity: int = Field(ge=1, le=100)
    currency: Literal["INR"] = "INR"

    @field_validator("label", "restaurant")
    @classmethod
    def _valid_text(cls, value: str) -> str:
        return _safe_text(value)


class VisibleOwnLine(StrictModel):
    alias: LineAlias = Field(pattern=LINE_ALIAS_RE)
    label: str = Field(min_length=1, max_length=90)
    quantity: int = Field(ge=1, le=100)
    line_total: int = Field(ge=0, le=MAX_MONEY)
    currency: Literal["INR"] = "INR"

    @field_validator("label")
    @classmethod
    def _valid_label(cls, value: str) -> str:
        return _safe_text(value)


class PendingHint(StrictModel):
    kind: PendingKind
    missing_field: str | None = Field(
        default=None,
        min_length=1,
        max_length=40,
        pattern=r"^[a-z][a-z0-9_]*$",
    )


class MinimalTurnContext(StrictModel):
    language_hint: Language = "und"
    browse: BrowseContext | None = None
    visible_options: list[VisibleOption] = Field(default_factory=list, max_length=3)
    visible_own_lines: list[VisibleOwnLine] = Field(default_factory=list, max_length=20)
    pending: PendingHint | None = None

    @model_validator(mode="after")
    def _unique_aliases(self):
        option_aliases = [item.alias for item in self.visible_options]
        if len(option_aliases) != len(set(option_aliases)):
            raise ValueError("Visible option aliases must be unique.")
        line_aliases = [item.alias for item in self.visible_own_lines]
        if len(line_aliases) != len(set(line_aliases)):
            raise ValueError("Visible own-line aliases must be unique.")
        return self


class InterpretRequest(StrictModel):
    current_text: str = Field(min_length=1, max_length=MAX_UTTERANCE_CHARS)
    minimal_context: MinimalTurnContext | None = None

    @field_validator("current_text")
    @classmethod
    def _valid_current_text(cls, value: str) -> str:
        return _safe_text(value)


def _normalize_schema(node):
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            if key in {"title", "description", "discriminator"}:
                continue
            if key == "oneOf":
                out["anyOf"] = _normalize_schema(value)
            else:
                out[key] = _normalize_schema(value)
        if out.get("type") == "object" and "properties" in out:
            out.setdefault("additionalProperties", False)
        return out
    if isinstance(node, list):
        return [_normalize_schema(value) for value in node]
    return node


def proposal_json_schema() -> dict:
    """Return the canonical portable JSON schema document for proposals."""
    return _normalize_schema(ProposedTurnV1.model_json_schema())


def contract_schema_document() -> dict:
    """Return the hash-pinned schema document reviewed in docs/contracts."""
    return proposal_json_schema()


def compute_contract_sha256() -> str:
    canonical = json.dumps(
        contract_schema_document(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf8")
    return hashlib.sha256(canonical).hexdigest()


CONTRACT_SHA256 = compute_contract_sha256()
