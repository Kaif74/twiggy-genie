"""P3 pure deterministic compiler and policy dry-run.

Consumes immutable P2 resolution/context plus copied authoritative facts and
emits only inert ReadPlan/Clarify/Reject/Noop/WouldMutate data. It never calls
commerce, tools, DB/MCP/HTTP, never writes state or creates quote/challenge/
approval tokens, and never executes a cart or checkout operation.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import genie.turn_types as tt
from genie.state_resolver import Resolution
from genie.turn_context import (
    BrowseState,
    ImmutableTurnContext,
    OperationOrigin,
    SelectedEvidence,
    validate_internal,
)

MAX_MONEY = tt.MAX_MONEY
MAX_QUANTITY = 100
REASON_RE = r"^[a-z][a-z0-9_]*$"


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


def _safe_text(value: str) -> str:
    if not value.strip():
        raise ValueError("Text must not be blank.")
    for ch in value:
        if ch == "\x00" or unicodedata.category(ch) in {"Cc", "Cs"}:
            raise ValueError("Text contains unsupported control characters.")
    return value


class CompileRules(StrictModel):
    diet: tt.Diet | None = None
    allergens: tuple[str, ...] = ()
    unverified_food_restriction: bool = False
    max_eta_minutes: int | None = Field(default=None, ge=0, le=1440)

    @field_validator("allergens", mode="before")
    @classmethod
    def _allergens_tuple(cls, value):
        if value is None:
            return ()
        return _as_tuple(value)

    @field_validator("allergens")
    @classmethod
    def _allergen_text(cls, value):
        for item in value:
            _safe_text(item)
        return value


class CompileDish(StrictModel):
    dish_id: str = Field(pattern=r"^D\d{4}$")
    name: str = Field(min_length=1, max_length=90)
    restaurant: str = Field(min_length=1, max_length=80)
    restaurant_id: str = Field(min_length=1, max_length=128)
    variant: str | None = Field(default=None, min_length=1, max_length=80)
    unit_price: int = Field(ge=0, le=MAX_MONEY)
    veg_type: Literal["veg", "nonveg", "egg"] = "veg"
    allergens: tuple[str, ...] = ()
    jain_friendly: bool = True
    available: bool = True
    open: bool = True
    spice_level: int = Field(default=2, ge=0, le=5)
    rating: float = Field(default=4.5, ge=0.0, le=5.0)
    restaurant_rating: float = Field(default=4.5, ge=0.0, le=5.0)
    eta_minutes: int = Field(ge=0, le=1440)

    @field_validator("allergens", mode="before")
    @classmethod
    def _allergens_tuple(cls, value):
        if value is None:
            return ()
        return _as_tuple(value)

    @field_validator("name", "restaurant", "variant", "allergens")
    @classmethod
    def _texts(cls, value):
        if value is None:
            return None
        if isinstance(value, str):
            return _safe_text(value)
        for item in value:
            _safe_text(item)
        return value


class CompileLine(StrictModel):
    line_id: str = Field(min_length=1, max_length=128)
    dish_id: str = Field(pattern=r"^D\d{4}$")
    label: str = Field(min_length=1, max_length=90)
    quantity: int = Field(ge=1, le=MAX_QUANTITY)
    contributor: str = Field(min_length=1, max_length=128)
    shared: bool = False
    line_total: int = Field(ge=0, le=MAX_MONEY)
    restaurant: str = Field(min_length=1, max_length=80)
    variant: str | None = Field(default=None, min_length=1, max_length=80)


class AuthoritativeFacts(StrictModel):
    actor: str = Field(min_length=1, max_length=128)
    cart: str = Field(min_length=1, max_length=128)
    scope_key: str = Field(min_length=1, max_length=128)
    generation: int = Field(ge=0)
    chat_revision: int = Field(ge=0)
    cart_revision: int = Field(ge=0)
    policy_version: int | None = Field(ge=0)
    profile_version: int | None = Field(ge=0)
    membership_version: int | None = Field(ge=0)
    is_group: bool
    is_host: bool
    is_member: bool
    closed: bool
    original_text: str = Field(min_length=1, max_length=tt.MAX_UTTERANCE_CHARS)
    rules: CompileRules
    actor_diet: tt.Diet | None
    saved_budget: int | None = Field(ge=0, le=MAX_MONEY)
    hard_cap: int | None = Field(ge=0, le=MAX_MONEY)
    extra_budget: int | None = Field(ge=0, le=MAX_MONEY)
    lines: tuple[CompileLine, ...] = Field(max_length=100)
    menu: tuple[CompileDish, ...] = Field(max_length=1000)
    group_member_diets: tuple[tt.Diet, ...] = Field(default=(), max_length=20)

    @field_validator("original_text")
    @classmethod
    def _valid_original(cls, value: str) -> str:
        return _safe_text(value)

    @field_validator("lines", "menu", "group_member_diets", mode="before")
    @classmethod
    def _tuples(cls, value):
        if value is None:
            raise ValueError("Required facts cannot be null.")
        return _as_tuple(value)

    @model_validator(mode="after")
    def _unique_records(self):
        line_ids = [item.line_id for item in self.lines]
        if len(line_ids) != len(set(line_ids)):
            raise ValueError("Line IDs must be unique.")
        dish_ids = [item.dish_id for item in self.menu]
        if len(dish_ids) != len(set(dish_ids)):
            raise ValueError("Menu dish IDs must be unique.")
        return self


Reason = str
Precondition = str


class CompileReadPlan(StrictModel):
    kind: Literal["read_plan"] = "read_plan"
    reason: str = Field(min_length=1, max_length=64, pattern=REASON_RE)
    browse: BrowseState | None = None
    purpose: Literal["browse", "additional"] = "browse"
    limit: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    available: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    browse_spend: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    quantity: int | None = Field(default=None, ge=1, le=MAX_QUANTITY)
    allow_other_dish: bool = False


class CompileClarify(StrictModel):
    kind: Literal["clarify"] = "clarify"
    reason: str = Field(min_length=1, max_length=64, pattern=REASON_RE)
    required_field: str | None = Field(
        default=None, min_length=1, max_length=40, pattern=REASON_RE
    )


class CompileReject(StrictModel):
    kind: Literal["reject"] = "reject"
    reason: str = Field(min_length=1, max_length=64, pattern=REASON_RE)


class CompileNoop(StrictModel):
    kind: Literal["noop"] = "noop"
    reason: str = Field(min_length=1, max_length=64, pattern=REASON_RE)


class CompileWouldMutate(StrictModel):
    kind: Literal["would_mutate"] = "would_mutate"
    reason: str = Field(min_length=1, max_length=64, pattern=REASON_RE)
    status: Literal["hypothetical", "blocked"]
    operation: Literal[
        "add", "set_total", "increment", "decrement", "multiply",
        "remove", "swap", "budget_change", "clear_own",
    ]
    target_dish_id: str | None = Field(default=None, pattern=r"^D\d{4}$")
    target_line_id: str | None = Field(default=None, min_length=1, max_length=128)
    replacement_dish_id: str | None = Field(default=None, pattern=r"^D\d{4}$")
    quantity: int | None = Field(default=None, ge=1, le=MAX_QUANTITY)
    factor: int | None = Field(default=None, ge=2, le=MAX_QUANTITY)
    resulting_quantity: int | None = Field(default=None, ge=0, le=1000)
    new_total: int | None = Field(default=None, ge=0, le=MAX_MONEY * 100)
    budget_scope: tt.BudgetScope | None = None
    budget_change: tt.BudgetChange | None = None
    budget_amount: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    resulting_budget_limit: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    blocked_reason: str | None = Field(
        default=None, min_length=1, max_length=64, pattern=REASON_RE
    )
    preconditions: tuple[Precondition, ...] = Field(default=(), max_length=32)
    origin_result_id: str | None = Field(default=None, max_length=128)
    origin_generation: int | None = Field(default=None, ge=0)
    origin_cart_revision: int | None = Field(default=None, ge=0)
    origin_quantity: int | None = Field(default=None, ge=1, le=MAX_QUANTITY)
    origin_spend: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    source_frame: BrowseState | None = None
    origin: OperationOrigin | None = None
    selected_evidence: tuple[SelectedEvidence, ...] = Field(default=(), max_length=32)
    remaining_blockers: tuple[str, ...] = Field(default=(), max_length=32)

    @field_validator("preconditions", "selected_evidence", "remaining_blockers", mode="before")
    @classmethod
    def _preconditions_tuple(cls, value):
        if value is None:
            return ()
        return _as_tuple(value)

    @field_validator("preconditions")
    @classmethod
    def _precondition_codes(cls, value):
        for item in value:
            if not re.fullmatch(REASON_RE, item):
                raise ValueError("Invalid precondition code.")
        return value

    @model_validator(mode="after")
    def _blocked_contract(self):
        if self.status == "blocked" and self.blocked_reason is None:
            raise ValueError("Blocked plan requires a blocked reason.")
        if self.status == "hypothetical" and self.blocked_reason is not None:
            raise ValueError("Hypothetical plan cannot carry a blocked reason.")
        return self


CompileDecision = Annotated[
    CompileReadPlan | CompileClarify | CompileReject | CompileNoop | CompileWouldMutate,
    Field(discriminator="kind"),
]


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _literal_issue(text: str) -> str | None:
    normalized = _normalize(text).strip()
    conditional = re.search(
        r"\b(?:if|when|suppose|assuming|imagine|pretend)\b[^.!?]{0,120}"
        r"\b(?:add|order|remove|swap|set|change|increase|raise|lower|decrease|double|make|limit)\b",
        normalized,
    ) or re.search(r"\bwhat if\b", normalized) or re.search(
        r"\bwhat would\b[^.!?]{0,80}\b(?:cost|be|happen)\b", normalized
    )
    if conditional:
        return "literal_conditional"
    quoted = re.search(
        r"(?:^|[\s,;:])(?:type|say|write|quote|message says|he said|she said|they said|merchant says?)\s+[\"'“]",
        normalized,
    ) or re.search(
        r"[\"'“][^\"'”]{0,120}\b(?:add|order|remove|swap|set|change|increase|raise|lower|decrease|double|make)\b[^\"'”]{0,120}[\"'”]",
        normalized,
    )
    if quoted:
        return "literal_quoted"
    if re.search(
        r"\b(?:do nothing|nothing yet|no action|never mind|forget it|skip it|wait)\b",
        normalized,
    ):
        return "literal_negated"
    negated = re.search(
        r"\b(?:don't|do not|dont|never|not now)\s+"
        r"(?:add|order|remove|swap|set|change|increase|raise|lower|decrease|double|make)\b",
        normalized,
    ) or re.search(
        r"\b(?:add|order|remove|swap|set|change|increase|raise|lower|decrease|double|make)\b"
        r"[^.!?]{0,40}\b(?:nahi|nahin|mat|not)\b",
        normalized,
    ) or re.search(
        r"\b(?:mat|nahi|nahin)\b[^.!?]{0,40}"
        r"\b(?:add|order|remove|swap|set|change|increase|raise|lower|decrease|double|make|karna)\b",
        normalized,
    )
    if negated:
        return "literal_negated"
    action_words = (
        r"\b(?:add|order|remove|delete|drop|swap|replace|set|change|update|increase|"
        r"raise|lower|decrease|reduce|double|triple|multiply|make|clear|empty|limit|"
        r"budget|cap|spend|give|get|include|bring|want)\b"
    )
    read_words = (
        r"\b(?:show|list|suggest|recommend|display|options?|what|which|"
        r"tell me|browse|find)\b"
    )
    if re.search(read_words, normalized) and not re.search(action_words, normalized):
        return "non_action_request"
    return None


_ORDINAL_WORDS = {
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


def _ordinal_grounded(text: str, ordinal: int) -> bool:
    normalized = _normalize(text)
    for word in _ORDINAL_WORDS.get(ordinal, ()):
        if re.search(rf"\b{re.escape(word)}\b", normalized):
            return True
    if re.search(rf"\b(?:number|option|choice|#)\s*{ordinal}\b", normalized):
        return True
    any_ordinal = any(
        re.search(rf"\b{re.escape(word)}\b", normalized)
        for words in _ORDINAL_WORDS.values()
        for word in words
    )
    return ordinal == 1 and not any_ordinal


def _alias_grounded(alias: str, text: str) -> bool:
    normalized = _normalize(text)
    if alias.casefold() in normalized:
        return True
    if alias.startswith("L") and alias[1:].isdigit():
        return _ordinal_grounded(text, int(alias[1:]))
    return False


def _quantity_claims(text: str) -> tuple[list[int], bool]:
    normalized = _normalize(text)
    currency = re.compile(
        r"(?:₹|rs\.?|inr|rupees?)\s*-?\d+(?:\.\d+)?|"
        r"\d+(?:\.\d+)?\s*(?:₹|rs\.?|inr|rupees?)"
    )
    cleaned = currency.sub(" ", normalized)
    cleaned = re.sub(
        r"\bline[\s-]*(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"\bl\d+\b", " ", cleaned)
    for words in _ORDINAL_WORDS.values():
        for word in words:
            cleaned = re.sub(rf"\b{re.escape(word)}\b", " ", cleaned)
    invalid = bool(
        re.search(r"(?:^|\s)-\s*\d", normalized)
        or re.search(r"\b\d+\.\d+\b", cleaned)
        or re.search(r"\b(?:minus|negative)\b", normalized)
    )
    claims = [int(match.group()) for match in re.finditer(r"\d+", cleaned)]
    for word, value in _WORD_NUMBERS.items():
        if re.search(rf"\b{re.escape(word)}\b", cleaned):
            claims.append(value)
    return claims, invalid


def _affirmative_operation(text: str, operation: str) -> bool:
    normalized = _normalize(text)
    patterns = {
        "add": r"\b(?:add|order|include|get|give|bring|want)\b",
        "set_total": r"\b(?:set|make|change|update|put)\b",
        "increment": r"\b(?:add|more|increase|raise)\b",
        "decrement": r"\b(?:less|reduce|decrease|remove|lower|fewer)\b",
        "multiply": r"\b(?:double|triple|multiply|times)\b",
        "remove": r"\b(?:remove|delete|drop|take|clear|change)\b",
        "swap": r"\b(?:swap|replace|instead|change)\b",
        "budget_change": r"\b(?:budget|limit|cap|spend|raise|lower|reduce|increase|set|change)\b",
        "clear_own": r"\b(?:clear|empty|remove all)\b",
    }
    pattern = patterns.get(operation)
    return bool(pattern and re.search(pattern, normalized))


def _verify_selected_evidence(decision, text: str) -> str | None:
    normalized = _normalize(text)
    for item in decision.selected_evidence:
        if _normalize(item.quote) not in normalized:
            return "evidence_not_grounded"
    if not decision.selected_evidence:
        return None
    if not any(item.slot == "action" for item in decision.selected_evidence):
        return "invalid_evidence"
    for item in decision.selected_evidence:
        if item.slot == "target_ordinal" and item.value is not None:
            try:
                ordinal = int(item.value)
            except (TypeError, ValueError):
                return "literal_target_not_grounded"
            if not _ordinal_grounded(text, ordinal):
                return "literal_target_not_grounded"
        elif item.slot in ("target_name", "line_name") and item.value is not None:
            base = re.sub(r"\s*\([^)]*\)\s*$", "", item.value)
            if (
                _normalize(item.value) not in normalized
                and _normalize(base) not in normalized
            ):
                return "literal_target_not_grounded"
        elif item.slot in ("target_variant", "target_venue") and item.value is not None:
            if _normalize(item.value) not in normalized:
                return "literal_target_not_grounded"
        elif item.slot == "target_code" and item.value is not None:
            if item.value.casefold() not in text.casefold():
                return "literal_target_not_grounded"
        elif (
            item.slot == "line_alias"
            and item.value is not None
            and not _alias_grounded(item.value, text)
        ):
            return "literal_target_not_grounded"
    return None


def _verify_quantity_semantics(decision, text: str) -> str | None:
    claims, invalid = _quantity_claims(text)
    if invalid:
        return "literal_value_not_grounded"
    op = decision.operation
    if op == "budget_change":
        return None
    if op == "remove":
        return None
    if op == "multiply":
        if decision.factor is None or decision.factor not in claims:
            return "literal_value_not_grounded"
        return None
    if op == "add":
        expected = decision.quantity if decision.quantity is not None else 1
        if not claims:
            return None if expected == 1 else "literal_value_not_grounded"
        if expected not in claims:
            return "literal_value_not_grounded"
        if decision.quantity is None and any(value != 1 for value in claims):
            return "literal_value_not_grounded"
        return None
    if op == "swap":
        if decision.quantity is not None and decision.quantity not in claims:
            return "literal_value_not_grounded"
        return None
    if decision.quantity is not None and decision.quantity not in claims:
        return "literal_value_not_grounded"
    return None


_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "double": 2,
}


def _number_in_text(text: str, value: int) -> bool:
    normalized = _normalize(text)
    digits = "".join(
        str(unicodedata.decimal(ch)) if ch.isdecimal() else ch for ch in normalized
    )
    tokens = set()
    for match in re.finditer(r"\d[\d,]*", digits):
        token = match.group(0).replace(",", "")
        if token.isdigit():
            tokens.add(int(token))
    for word, number in _WORD_NUMBERS.items():
        if re.search(rf"\b{re.escape(word)}\b", normalized) and number == value:
            return True
    return value in tokens


def _value_grounded(text: str, value: int | None, *, always: bool = False) -> bool:
    if value is None:
        return True
    if not always and value == 1:
        return True
    return _number_in_text(text, value)


def _eligible(dish: CompileDish, diet: tt.Diet | None) -> bool:
    if diet in (None, "nonveg"):
        return True
    if diet == "eggetarian":
        return dish.veg_type != "nonveg"
    if diet == "veg":
        return dish.veg_type == "veg"
    if diet == "jain":
        return dish.veg_type == "veg" and dish.jain_friendly
    return False


def _preconditions(*groups) -> tuple[str, ...]:
    result = []
    for group in groups:
        for item in group or ():
            if item not in result:
                result.append(item)
    for required in (
        "current_scope", "current_generation", "current_revision",
        "current_policy", "literal_evidence", "policy_checked", "atomic_receipt",
    ):
        if required not in result:
            result.append(required)
    return tuple(result)


def _reject(reason: str) -> CompileReject:
    return CompileReject(reason=reason)


def _clarify(reason: str, field: str | None = None) -> CompileClarify:
    return CompileClarify(reason=reason, required_field=field)


def _blocked(
    decision,
    reason: str,
    *,
    operation=None,
    **updates,
) -> CompileWouldMutate:
    values = {
        "reason": decision.reason,
        "status": "blocked",
        "operation": operation or decision.operation,
        "target_dish_id": decision.target_dish_id,
        "target_line_id": decision.target_line_id,
        "replacement_dish_id": decision.replacement_dish_id,
        "quantity": decision.quantity,
        "factor": decision.factor,
        "budget_scope": decision.budget_scope,
        "budget_change": decision.budget_change,
        "budget_amount": decision.budget_amount,
        "blocked_reason": reason,
        "preconditions": _preconditions(decision.preconditions),
        "origin_result_id": decision.origin_result_id,
        "origin_generation": decision.origin_generation,
        "origin_cart_revision": decision.origin_cart_revision,
        "origin_quantity": decision.origin_quantity,
        "origin_spend": decision.origin_spend,
        "source_frame": decision.source_frame,
        "origin": decision.origin,
        "selected_evidence": decision.selected_evidence,
    }
    values.update(updates)
    return CompileWouldMutate(**values)


def _hypothetical(
    decision,
    *,
    operation=None,
    preconditions=(),
    **updates,
) -> CompileWouldMutate:
    values = {
        "reason": decision.reason,
        "status": "hypothetical",
        "operation": operation or decision.operation,
        "target_dish_id": decision.target_dish_id,
        "target_line_id": decision.target_line_id,
        "replacement_dish_id": decision.replacement_dish_id,
        "quantity": decision.quantity,
        "factor": decision.factor,
        "budget_scope": decision.budget_scope,
        "budget_change": decision.budget_change,
        "budget_amount": decision.budget_amount,
        "blocked_reason": None,
        "preconditions": _preconditions(decision.preconditions, preconditions),
        "origin_result_id": decision.origin_result_id,
        "origin_generation": decision.origin_generation,
        "origin_cart_revision": decision.origin_cart_revision,
        "origin_quantity": decision.origin_quantity,
        "origin_spend": decision.origin_spend,
        "source_frame": decision.source_frame,
        "origin": decision.origin,
        "selected_evidence": decision.selected_evidence,
    }
    values.update(updates)
    return CompileWouldMutate(**values)


def _origin_authority_matches(decision_origin, context_origin) -> bool:
    fields = (
        "actor", "cart", "scope_key", "generation", "chat_revision",
        "cart_revision", "request_key", "payload_fingerprint",
        "policy_version", "profile_version", "membership_version",
        "memory_enabled", "memory_epoch", "now",
    )
    return all(
        getattr(decision_origin, name) == getattr(context_origin, name)
        for name in fields
    )


def _scope_issue(context: ImmutableTurnContext, facts: AuthoritativeFacts, *, require_versions: bool) -> str | None:
    if (
        context.actor != facts.actor
        or context.cart != facts.cart
        or context.scope_key != facts.scope_key
        or context.generation != facts.generation
        or context.cart_revision != facts.cart_revision
        or context.chat_revision != facts.chat_revision
    ):
        return "stale_scope"
    for attr in ("policy_version", "profile_version", "membership_version"):
        context_value = getattr(context.origin, attr)
        facts_value = getattr(facts, attr)
        if context_value is not None and facts_value is not None and context_value != facts_value:
            return "stale_scope"
        if require_versions and (context_value is None or facts_value is None):
            return "insufficient_origin"
    return None


def _validate_cart(facts: AuthoritativeFacts, *, ignore_line: str | None = None):
    menu = {item.dish_id: item for item in facts.menu}
    lines = {item.line_id: item for item in facts.lines}
    total = 0
    for item in facts.lines:
        if item.line_id == ignore_line:
            continue
        dish = menu.get(item.dish_id)
        if dish is None:
            return None, "insufficient_facts"
        if dish.unit_price * item.quantity != item.line_total:
            return None, "inconsistent_line_total"
        total += dish.unit_price * item.quantity
    return (menu, lines, total), None


def _dish_food_blockers(
    facts: AuthoritativeFacts,
    dish: CompileDish,
    *,
    shared: bool = False,
    check_actor_diet: bool = True,
) -> list[str]:
    blockers = []
    if set(facts.rules.allergens).intersection(dish.allergens):
        blockers.append("food_policy_conflict_allergen")
    if not _eligible(dish, facts.rules.diet):
        blockers.append("food_policy_conflict_diet")
    if check_actor_diet and not _eligible(dish, facts.actor_diet):
        blockers.append("food_policy_conflict_diet")
    if shared and facts.group_member_diets and not all(
        _eligible(dish, diet) for diet in facts.group_member_diets
    ):
        blockers.append("food_policy_conflict_diet")
    return blockers


def _frame_blocker(
    frame: BrowseState | None,
    dish: CompileDish,
    *,
    new_total: int,
    menu: dict[str, CompileDish],
    context: ImmutableTurnContext,
) -> str | None:
    if frame is None:
        return None
    if not context.memory_enabled and (frame.history_mode is not None or frame.exclude_last):
        return "memory_disabled"
    money = frame.money
    if money is None and frame.spend is not None:
        value = new_total
        if value > frame.spend:
            return "origin_filter_mismatch"
    if money is not None:
        value = dish.unit_price if money.scope == "unit" else new_total
        if (
            money.minimum is not None
            and (
                value < money.minimum
                or (value == money.minimum and not money.minimum_inclusive)
            )
        ):
            return "origin_filter_mismatch"
        if (
            money.maximum is not None
            and (
                value > money.maximum
                or (value == money.maximum and not money.maximum_inclusive)
            )
        ):
            return "origin_filter_mismatch"
    if frame.min_dish_rating is not None and dish.rating < frame.min_dish_rating:
        return "origin_filter_mismatch"
    if frame.max_dish_rating is not None and dish.rating > frame.max_dish_rating:
        return "origin_filter_mismatch"
    if (
        frame.min_restaurant_rating is not None
        and dish.restaurant_rating < frame.min_restaurant_rating
    ):
        return "origin_filter_mismatch"
    if (
        frame.max_restaurant_rating is not None
        and dish.restaurant_rating > frame.max_restaurant_rating
    ):
        return "origin_filter_mismatch"
    if frame.min_spice is not None and dish.spice_level < frame.min_spice:
        return "origin_filter_mismatch"
    if frame.max_spice is not None and dish.spice_level > frame.max_spice:
        return "origin_filter_mismatch"
    if frame.diet is not None and not _eligible(dish, frame.diet):
        return "origin_filter_mismatch"
    if frame.restaurant and dish.restaurant.casefold() != frame.restaurant.casefold():
        return "origin_filter_mismatch"
    if frame.restaurant_id and dish.restaurant_id != frame.restaurant_id:
        return "origin_filter_mismatch"
    if frame.excluded_dish and dish.name.casefold() == frame.excluded_dish.casefold():
        return "origin_filter_mismatch"
    if (
        frame.excluded_restaurant
        and dish.restaurant.casefold() == frame.excluded_restaurant.casefold()
    ):
        return "origin_filter_mismatch"
    if frame.excluded_cheapest_price is not None and dish.unit_price == frame.excluded_cheapest_price:
        return "origin_filter_mismatch"
    if frame.exclude_cheapest and menu:
        cheapest = min(item.unit_price for item in menu.values())
        if dish.unit_price <= cheapest:
            return "origin_filter_mismatch"
    return None


def _basket_candidate_blockers(
    facts: AuthoritativeFacts,
    *,
    menu: dict[str, CompileDish],
    lines: dict[str, CompileLine],
    target_dish: CompileDish,
    new_total: int,
    context: ImmutableTurnContext,
    frame: BrowseState | None,
    replacement_line: tuple[str, CompileDish] | None = None,
) -> list[str]:
    blockers = []
    if facts.rules.unverified_food_restriction:
        blockers.append("unverified_food_restriction")
    candidate_dishes: list[tuple[CompileDish, bool]] = []
    for item in facts.lines:
        dish = (
            replacement_line[1]
            if replacement_line is not None and item.line_id == replacement_line[0]
            else menu.get(item.dish_id)
        )
        if dish is None:
            return ["insufficient_facts"]
        if not dish.available:
            blockers.append("catalog_unavailable")
        if not dish.open:
            blockers.append("restaurant_closed")
        candidate_dishes.append((dish, item.shared))
        blockers.extend(_dish_food_blockers(
            facts,
            dish,
            shared=item.shared,
            check_actor_diet=item.contributor == facts.actor,
        ))
    if not target_dish.available:
        blockers.append("catalog_unavailable")
    if not target_dish.open:
        blockers.append("restaurant_closed")
    blockers.extend(_dish_food_blockers(facts, target_dish))
    restaurants = {dish.restaurant_id for dish, _ in candidate_dishes}
    if target_dish.restaurant_id not in restaurants:
        restaurants.add(target_dish.restaurant_id)
    if len(restaurants) > 1:
        blockers.append("multiple_restaurants")
    eta = max(
        [target_dish.eta_minutes, *(dish.eta_minutes for dish, _ in candidate_dishes)],
        default=0,
    )
    if facts.rules.max_eta_minutes is not None and eta > facts.rules.max_eta_minutes:
        blockers.append("eta_limit_exceeded")
    if facts.hard_cap is None and facts.saved_budget is None and facts.extra_budget is None:
        blockers.append("budget_facts_unavailable")
    frame_reason = _frame_blocker(
        frame, target_dish, new_total=new_total, menu=menu, context=context
    )
    if frame_reason is not None:
        blockers.append(frame_reason)
    return blockers


def _origin_result_source(context: ImmutableTurnContext):
    if context.result_set is not None:
        return context.result_set
    pending = context.pending
    return getattr(pending, "origin_result", None)


def _map_non_mutating(resolution: Resolution) -> CompileDecision:
    decision = resolution.decision
    kind = decision.kind
    if kind == "read_plan":
        return CompileReadPlan(
            reason=decision.reason,
            browse=getattr(decision, "browse", None),
            purpose=getattr(decision, "purpose", "browse"),
            limit=getattr(decision, "limit", None),
            available=getattr(decision, "available", None),
            browse_spend=getattr(decision, "browse_spend", None),
            quantity=getattr(decision, "quantity", None),
            allow_other_dish=getattr(decision, "allow_other_dish", False),
        )
    if kind == "clarify":
        return _clarify(decision.reason, getattr(decision, "required_field", None))
    if kind == "reject":
        return _reject(decision.reason)
    if kind == "ack":
        return CompileNoop(reason=decision.reason)
    return _reject("unsupported_action")


def compile_plan(resolution, context, authoritative_facts) -> CompileDecision:
    """Compile one P2 resolution into an inert P3 decision against frozen facts."""
    try:
        if isinstance(resolution, Resolution) or type(resolution) is dict:
            resolution = validate_internal(Resolution, resolution)
        else:
            return _reject("invalid_input")
    except Exception:  # noqa: BLE001 - malformed resolution fails closed
        return _reject("invalid_input")
    try:
        if isinstance(context, ImmutableTurnContext) or type(context) is dict:
            context = validate_internal(ImmutableTurnContext, context)
        else:
            return _reject("invalid_input")
    except Exception:  # noqa: BLE001 - malformed context fails closed
        return _reject("invalid_input")
    try:
        if isinstance(authoritative_facts, AuthoritativeFacts) or type(authoritative_facts) is dict:
            facts = validate_internal(AuthoritativeFacts, authoritative_facts)
        else:
            return _reject("invalid_input")
    except Exception:  # noqa: BLE001 - invalid facts fail closed
        return _reject("invalid_input")

    decision = resolution.decision
    scope_issue = _scope_issue(
        context, facts, require_versions=decision.kind == "would_mutate"
    )
    if scope_issue is not None:
        return _reject(scope_issue)
    if decision.kind != "would_mutate":
        return _map_non_mutating(resolution)
    if decision.origin is None:
        return _reject("invalid_origin")
    if not _origin_authority_matches(decision.origin, context.origin):
        return _reject("stale_scope")
    if decision.origin.result_id is not None and decision.origin.result_id != context.origin.result_id:
        return _reject("stale_result_reference")
    if (
        decision.origin.question_id is not None
        and decision.origin.question_id != context.origin.question_id
    ):
        return _reject("stale_scope")
    if not context.origin.request_key or not context.origin.payload_fingerprint:
        return _reject("insufficient_origin")

    if decision.operation == "legacy_pending_answer":
        return _reject("legacy_capability_existing_flow")
    if decision.operation not in {
        "add", "set_total", "increment", "decrement", "multiply",
        "remove", "swap", "budget_change", "clear_own",
    }:
        return _reject("unsupported_action")
    if decision.status == "blocked":
        reason = decision.blocked_reason or "action_blocked"
        return _blocked(decision, reason, remaining_blockers=(reason,))
    if facts.closed:
        return _reject("closed_cart")
    if facts.is_group and not facts.is_member:
        return _reject("role_not_permitted")

    issue = _literal_issue(facts.original_text)
    if issue is not None:
        return _reject(issue)
    if decision.operation == "clear_own":
        return _blocked(decision, "clear_own_not_enabled")
    if decision.selected_evidence and not _affirmative_operation(
        facts.original_text, decision.operation
    ):
        return _reject("literal_non_action")
    if "fresh_explicit_code" in decision.preconditions:
        code = (decision.target_dish_id or "").casefold()
        if not code or code not in facts.original_text.casefold():
            return _reject("literal_target_not_grounded")
    evidence_issue = _verify_selected_evidence(decision, facts.original_text)
    if evidence_issue is not None:
        return _reject(evidence_issue)
    quantity_issue = _verify_quantity_semantics(decision, facts.original_text)
    if quantity_issue is not None:
        return _reject(quantity_issue)

    # Origin result freshness/proof.
    if decision.origin_result_id is not None:
        if context.result_issue is not None:
            return _reject("stale_result_reference")
        source = _origin_result_source(context)
        if (
            source is None
            or source.id != decision.origin_result_id
            or source.generation != context.generation
            or source.cart_revision != context.cart_revision
            or source.expires <= context.now
        ):
            return _reject("stale_result_reference")
        if decision.origin_generation is not None and decision.origin_generation != context.generation:
            return _reject("stale_result_reference")
        if (
            decision.origin_cart_revision is not None
            and decision.origin_cart_revision != context.cart_revision
        ):
            return _reject("stale_result_reference")
        if decision.source_frame is not None and source.frame != decision.source_frame:
            return _reject("stale_result_reference")
        if not context.memory_enabled and source.frame is not None and (
            source.frame.history_mode is not None
            or source.frame.exclude_last
            or any(entry.source == "inherited" for entry in source.frame.provenance)
        ):
            return _reject("memory_disabled")
        if decision.origin_quantity is not None and source.quantity != decision.origin_quantity:
            return _reject("stale_result_reference")
        if decision.origin_spend != source.spend:
            return _reject("stale_result_reference")
        proof_dish = (
            decision.replacement_dish_id
            if decision.operation == "swap"
            else decision.target_dish_id
        )
        if proof_dish and proof_dish not in source.options:
            return _reject("stale_result_reference")

    op = decision.operation
    if op == "budget_change" and not _value_grounded(
        facts.original_text, decision.budget_amount, always=True
    ):
        return _reject("literal_value_not_grounded")

    parsed, cart_error = _validate_cart(facts)
    if cart_error is not None:
        return _reject(cart_error)
    menu, lines, current_total = parsed

    if op == "remove":
        if decision.target_line_id is None:
            return _blocked(decision, "target_fact_mismatch")
        target_line = lines.get(decision.target_line_id)
        if target_line is None:
            return _blocked(decision, "target_fact_mismatch")
        if decision.target_dish_id is not None and decision.target_dish_id != target_line.dish_id:
            return _blocked(decision, "target_fact_mismatch")
        if target_line.contributor != facts.actor:
            return _blocked(decision, "role_not_permitted")
        parsed_remaining, cart_error = _validate_cart(
            facts, ignore_line=target_line.line_id
        )
        if cart_error is not None:
            return _reject(cart_error)
        remaining_menu, _, new_total = parsed_remaining
        remaining_blockers = []
        if facts.rules.unverified_food_restriction:
            remaining_blockers.append("unverified_food_restriction")
        remaining_restaurants = set()
        remaining_eta = 0
        for item in facts.lines:
            if item.line_id == target_line.line_id:
                continue
            dish = remaining_menu[item.dish_id]
            remaining_restaurants.add(dish.restaurant_id)
            remaining_eta = max(remaining_eta, dish.eta_minutes)
            if not dish.available:
                remaining_blockers.append("catalog_unavailable")
            if not dish.open:
                remaining_blockers.append("restaurant_closed")
            remaining_blockers.extend(_dish_food_blockers(
                facts,
                dish,
                shared=item.shared,
                check_actor_diet=item.contributor == facts.actor,
            ))
        if len(remaining_restaurants) > 1:
            remaining_blockers.append("multiple_restaurants")
        if (
            facts.rules.max_eta_minutes is not None
            and remaining_eta > facts.rules.max_eta_minutes
        ):
            remaining_blockers.append("eta_limit_exceeded")
        if facts.hard_cap is not None and new_total > facts.hard_cap:
            remaining_blockers.append("hard_cap_exceeded")
        return _hypothetical(
            decision,
            preconditions=("actor_ownership", "quantity_arithmetic"),
            resulting_quantity=0,
            new_total=new_total,
            remaining_blockers=tuple(dict.fromkeys(remaining_blockers)),
        )

    if op == "budget_change":
        scope = decision.budget_scope
        evidence_change = next(
            (
                item.value for item in decision.selected_evidence
                if item.slot == "budget_change"
            ),
            None,
        )
        if (
            decision.budget_change not in ("set", "raise_by", "lower_by")
            or (evidence_change is not None and evidence_change not in ("set", "raise_by", "lower_by"))
        ):
            return _clarify("budget_change_unspecified", "operation")
        if scope == "browse_filter":
            return _reject("invalid_budget_scope")
        if scope == "unspecified" or scope is None:
            return _clarify("budget_scope_missing", "budget_scope")
        if decision.budget_amount is None:
            return _clarify("budget_amount_missing", "budget_amount")
        if scope == "saved_profile":
            return _blocked(decision, "saved_profile_requires_existing_route")
        if scope == "group_limit" and not facts.is_group:
            return _reject("group_scope_missing")
        if scope not in ("order_hard_cap", "group_limit"):
            return _reject("invalid_budget_scope")
        if not facts.is_host:
            return _blocked(decision, "role_not_permitted")
        if facts.hard_cap is None and facts.saved_budget is None and facts.extra_budget is None:
            return _reject("insufficient_facts")
        amount = decision.budget_amount
        if decision.budget_change in ("raise_by", "lower_by"):
            if facts.hard_cap is None:
                return _clarify("budget_current_scope_unknown", "budget_amount")
            if decision.budget_change == "raise_by":
                new_limit = facts.hard_cap + amount
            else:
                new_limit = facts.hard_cap - amount
        else:
            new_limit = amount
        if new_limit < 0 or new_limit > MAX_MONEY:
            return _blocked(decision, "budget_amount_invalid")
        extra_preconditions = (
            ("existing_lines_preserved",) if new_limit < current_total else ()
        )
        return _hypothetical(
            decision,
            preconditions=(
                "role_authority", "budget_arithmetic", *extra_preconditions,
            ),
            resulting_budget_limit=new_limit,
            new_total=current_total,
        )

    # Target line resolution for line operations.
    if op in ("set_total", "increment", "decrement", "multiply", "swap"):
        if decision.target_line_id is None:
            return _blocked(decision, "target_fact_mismatch")
        target_line = lines.get(decision.target_line_id)
        if target_line is None:
            return _blocked(decision, "target_fact_mismatch")
        if decision.target_dish_id is not None and decision.target_dish_id != target_line.dish_id:
            return _blocked(decision, "target_fact_mismatch")
        if target_line.contributor != facts.actor:
            return _blocked(decision, "role_not_permitted")
        target_dish = menu.get(target_line.dish_id)
        if target_dish is None:
            return _reject("target_not_found")
        target_dish_id = target_line.dish_id
    else:
        target_line = None
        target_dish_id = decision.target_dish_id
        if target_dish_id is None:
            return _reject("target_not_found")
        target_dish = menu.get(target_dish_id)
        if target_dish is None:
            return _reject("target_not_found")

    replacement_dish = None
    if op == "swap":
        replacement = decision.replacement_dish_id
        if replacement is None or replacement not in menu:
            return _reject("target_not_found")
        replacement_dish = menu[replacement]
    effective_dish = replacement_dish if op == "swap" else target_dish
    if not effective_dish.available:
        return _blocked(decision, "catalog_unavailable")
    if not effective_dish.open:
        return _blocked(decision, "restaurant_closed")
    visible = {item.dish_id: item for item in context.visible_options}
    shown = visible.get(effective_dish.dish_id)
    if shown is not None and (
        shown.restaurant != effective_dish.restaurant
        or (shown.variant or None) != (effective_dish.variant or None)
    ):
        return _blocked(decision, "target_fact_mismatch")

    if op == "add":
        add_qty = decision.quantity if decision.quantity is not None else 1
        matching = [
            item for item in facts.lines
            if item.contributor == facts.actor
            and item.dish_id == target_dish_id
            and item.shared is False
        ]
        if len(matching) > 1:
            return _reject("ambiguous_commerce_lines")
        matching_line = matching[0] if matching else None
        resulting_qty = (matching_line.quantity if matching_line is not None else 0) + add_qty
        if resulting_qty > MAX_QUANTITY:
            return _blocked(decision, "quantity_out_of_range")
        new_total = current_total + target_dish.unit_price * add_qty
        preconditions = ("quantity_arithmetic", "budget_arithmetic")
        replacement_line = None
    elif op == "swap":
        result_qty = (
            decision.quantity if decision.quantity is not None else target_line.quantity
        )
        if decision.quantity is None:
            claims, _ = _quantity_claims(facts.original_text)
            if any(value != target_line.quantity for value in claims):
                return _reject("literal_value_not_grounded")
        if not 1 <= result_qty <= MAX_QUANTITY:
            return _blocked(decision, "quantity_out_of_range")
        new_total = (
            current_total
            - target_line.line_total
            + replacement_dish.unit_price * result_qty
        )
        resulting_qty = result_qty
        preconditions = ("actor_ownership", "quantity_arithmetic", "budget_arithmetic")
        replacement_line = (target_line.line_id, replacement_dish)
    else:
        if op == "set_total":
            if decision.quantity is None:
                return _clarify("quantity_missing", "quantity")
            resulting_qty = decision.quantity
        elif op == "increment":
            if decision.quantity is None:
                return _clarify("quantity_missing", "quantity")
            resulting_qty = target_line.quantity + decision.quantity
        elif op == "decrement":
            if decision.quantity is None:
                return _clarify("quantity_missing", "quantity")
            resulting_qty = target_line.quantity - decision.quantity
            if resulting_qty < 1:
                return _blocked(decision, "quantity_below_one")
        elif op == "multiply":
            if decision.factor is None:
                return _clarify("quantity_missing", "quantity")
            resulting_qty = target_line.quantity * decision.factor
        else:
            return _reject("unsupported_action")
        if resulting_qty > MAX_QUANTITY:
            return _blocked(decision, "quantity_out_of_range")
        new_total = (
            current_total
            - target_line.line_total
            + target_dish.unit_price * resulting_qty
        )
        preconditions = ("actor_ownership", "quantity_arithmetic", "budget_arithmetic")
        replacement_line = None

    blockers = _basket_candidate_blockers(
        facts,
        menu=menu,
        lines=lines,
        target_dish=effective_dish,
        new_total=new_total,
        context=context,
        frame=decision.source_frame,
        replacement_line=replacement_line,
    )
    if decision.origin_spend is not None and new_total > decision.origin_spend:
        blockers.append("origin_spend_exceeded")
    if blockers:
        return _blocked(
            decision,
            blockers[0],
            new_total=new_total,
            resulting_quantity=resulting_qty,
            remaining_blockers=tuple(dict.fromkeys(blockers)),
        )
    cap_decision = _cap_check(decision, facts, new_total)
    if cap_decision is not None:
        return cap_decision
    return _hypothetical(
        decision,
        preconditions=preconditions,
        resulting_quantity=resulting_qty,
        new_total=new_total,
    )


def _cap_check(decision, facts: AuthoritativeFacts, new_total: int):
    if facts.hard_cap is not None and new_total > facts.hard_cap:
        return _blocked(decision, "hard_cap_exceeded", new_total=new_total)
    limits = [value for value in (facts.saved_budget, facts.hard_cap) if value is not None]
    fresh_cap = min(limits) if limits else MAX_MONEY
    if new_total > fresh_cap:
        return _blocked(decision, "effective_budget_exceeded", new_total=new_total)
    return None
