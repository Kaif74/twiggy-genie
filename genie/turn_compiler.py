"""P3 pure deterministic compiler and policy dry-run.

Consumes immutable P2 resolution/context plus copied authoritative facts and
emits only inert ReadPlan/Clarify/Reject/Noop/WouldMutate data. It never calls
commerce, tools, DB/MCP/HTTP, never writes state or creates quote/challenge/
approval tokens, and never executes a cart or checkout operation.
"""

from __future__ import annotations

import copy
import re
import unicodedata
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import genie.turn_types as tt
from genie.state_resolver import Resolution
from genie.turn_context import BrowseState, ImmutableTurnContext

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
        if ch == "\x00" or ord(ch) < 32:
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
    variant: str | None = Field(default=None, min_length=1, max_length=80)
    unit_price: int = Field(ge=0, le=MAX_MONEY)
    veg_type: Literal["veg", "nonveg", "egg"] = "veg"
    allergens: tuple[str, ...] = ()
    jain_friendly: bool = True
    available: bool = True
    open: bool = True
    spice_level: int = Field(default=2, ge=0, le=5)
    rating: float = Field(default=4.5, ge=0.0, le=5.0)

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
    is_group: bool = False
    is_host: bool = True
    is_member: bool = True
    closed: bool = False
    original_text: str = Field(min_length=1, max_length=tt.MAX_UTTERANCE_CHARS)
    rules: CompileRules = Field(default_factory=CompileRules)
    actor_diet: tt.Diet | None = None
    saved_budget: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    hard_cap: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    extra_budget: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    lines: tuple[CompileLine, ...] = Field(default=(), max_length=100)
    menu: tuple[CompileDish, ...] = Field(default=(), max_length=1000)

    @field_validator("original_text")
    @classmethod
    def _valid_original(cls, value: str) -> str:
        return _safe_text(value)

    @field_validator("lines", "menu", mode="before")
    @classmethod
    def _tuples(cls, value):
        if value is None:
            return ()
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

    @field_validator("preconditions", mode="before")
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
    negated = re.search(
        r"\b(?:don't|do not|dont|never|not now)\s+"
        r"(?:add|order|remove|swap|set|change|increase|raise|lower|decrease|double|make)\b",
        normalized,
    ) or re.search(
        r"\b(?:add|order|remove|swap|set|change|increase|raise|lower|decrease|double|make)\b"
        r"[^.!?]{0,40}\b(?:nahi|nahin|mat|not)\b",
        normalized,
    )
    if negated:
        return "literal_negated"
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
    }
    values.update(updates)
    return CompileWouldMutate(**values)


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
    if not isinstance(resolution, Resolution):
        return _reject("invalid_input")
    if not isinstance(context, ImmutableTurnContext):
        return _reject("invalid_input")
    if isinstance(authoritative_facts, dict):
        try:
            facts = AuthoritativeFacts.model_validate(copy.deepcopy(authoritative_facts))
        except Exception:  # noqa: BLE001 - invalid facts fail closed
            return _reject("invalid_input")
    elif isinstance(authoritative_facts, AuthoritativeFacts):
        try:
            facts = AuthoritativeFacts.model_validate(
                authoritative_facts.model_dump(mode="json")
            )
        except Exception:  # noqa: BLE001 - invalid facts fail closed
            return _reject("invalid_input")
    else:
        return _reject("invalid_input")

    decision = resolution.decision
    if decision.kind != "would_mutate":
        return _map_non_mutating(resolution)

    if decision.operation == "legacy_pending_answer":
        return _reject("legacy_capability_existing_flow")
    if decision.operation not in {
        "add", "set_total", "increment", "decrement", "multiply",
        "remove", "swap", "budget_change", "clear_own",
    }:
        return _reject("unsupported_action")

    # Freshness/scope must match the immutable admitted snapshot and facts.
    if (
        context.actor != facts.actor
        or context.cart != facts.cart
        or context.scope_key != facts.scope_key
        or context.generation != facts.generation
        or context.cart_revision != facts.cart_revision
        or context.chat_revision != facts.chat_revision
    ):
        return _reject("stale_scope")
    if facts.closed:
        return _reject("closed_cart")
    if facts.is_group and not facts.is_member:
        return _reject("role_not_permitted")

    # Literal action polarity/shape and exact numeric/target grounding.
    issue = _literal_issue(facts.original_text)
    if issue is not None:
        return _reject(issue)
    if decision.operation == "clear_own":
        return _blocked(decision, "clear_own_not_enabled")
    if "fresh_explicit_code" in decision.preconditions:
        code = (decision.target_dish_id or "").casefold()
        if not code or code not in facts.original_text.casefold():
            return _reject("literal_target_not_grounded")

    # Origin result freshness/proof.
    if decision.origin_result_id is not None:
        if context.result_issue is not None:
            return _reject("stale_result_reference")
        source = context.result_set
        if source is None and isinstance(context.pending, object):
            pending_origin = getattr(context.pending, "origin_result", None)
            if pending_origin is not None:
                source = pending_origin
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
        if decision.target_dish_id and decision.target_dish_id not in source.options:
            return _reject("stale_result_reference")

    # Literal values for count/factor/budget amount.
    op = decision.operation
    if op == "budget_change":
        if not _value_grounded(facts.original_text, decision.budget_amount, always=True):
            return _reject("literal_value_not_grounded")
    elif op == "multiply":
        if decision.factor is None or not _number_in_text(facts.original_text, decision.factor):
            return _reject("literal_value_not_grounded")
    else:
        if not _value_grounded(facts.original_text, decision.quantity):
            return _reject("literal_value_not_grounded")
        if op == "swap" and not _value_grounded(facts.original_text, decision.quantity):
            return _reject("literal_value_not_grounded")

    if facts.rules.unverified_food_restriction:
        return _blocked(decision, "unverified_food_restriction")

    menu = {item.dish_id: item for item in facts.menu}
    lines = {item.line_id: item for item in facts.lines}
    current_total = sum(item.line_total for item in facts.lines)

    if op == "budget_change":
        scope = decision.budget_scope
        if scope == "browse_filter":
            return _reject("invalid_budget_scope")
        if scope == "unspecified" or scope is None:
            return _clarify("budget_scope_missing", "budget_scope")
        if decision.budget_amount is None:
            return _clarify("budget_amount_missing", "budget_amount")
        if scope == "saved_profile":
            return _blocked(decision, "saved_profile_requires_existing_route")
        if scope not in ("order_hard_cap", "group_limit"):
            return _reject("invalid_budget_scope")
        if not facts.is_host:
            return _blocked(decision, "role_not_permitted")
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
    if op in ("set_total", "increment", "decrement", "multiply", "remove", "swap"):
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

    if target_dish is not None:
        if not target_dish.available:
            return _blocked(decision, "catalog_unavailable")
        if not target_dish.open:
            return _blocked(decision, "restaurant_closed")
        # Exact venue/variant proof against currently displayed card facts.
        visible = {item.dish_id: item for item in context.visible_options}
        shown = visible.get(target_dish.dish_id)
        if shown is not None and (
            shown.restaurant != target_dish.restaurant
            or (shown.variant or None) != (target_dish.variant or None)
        ):
            return _blocked(decision, "target_fact_mismatch")
        avoid = set(facts.rules.allergens)
        if avoid.intersection(target_dish.allergens):
            return _blocked(decision, "food_policy_conflict_allergen")
        if not _eligible(target_dish, facts.rules.diet) or not _eligible(
            target_dish, facts.actor_diet
        ):
            return _blocked(decision, "food_policy_conflict_diet")

    if op == "remove":
        new_total = sum(
            item.line_total for item in facts.lines if item.line_id != target_line.line_id
        )
        return _hypothetical(
            decision,
            preconditions=("actor_ownership", "quantity_arithmetic"),
            resulting_quantity=0,
            new_total=new_total,
        )

    if op == "swap":
        replacement = decision.replacement_dish_id
        if replacement is None or replacement not in menu:
            return _reject("target_not_found")
        replacement_dish = menu[replacement]
        if not replacement_dish.available:
            return _blocked(decision, "catalog_unavailable")
        if not replacement_dish.open:
            return _blocked(decision, "restaurant_closed")
        avoid = set(facts.rules.allergens)
        if avoid.intersection(replacement_dish.allergens):
            return _blocked(decision, "food_policy_conflict_allergen")
        if not _eligible(replacement_dish, facts.rules.diet) or not _eligible(
            replacement_dish, facts.actor_diet
        ):
            return _blocked(decision, "food_policy_conflict_diet")
        result_qty = decision.quantity if decision.quantity is not None else target_line.quantity
        if not 1 <= result_qty <= MAX_QUANTITY:
            return _blocked(decision, "quantity_out_of_range")
        other_total = sum(
            item.line_total for item in facts.lines if item.line_id != target_line.line_id
        )
        new_total = other_total + replacement_dish.unit_price * result_qty
        cap_decision = _cap_check(decision, facts, new_total)
        if cap_decision is not None:
            return cap_decision
        return _hypothetical(
            decision,
            preconditions=("actor_ownership", "quantity_arithmetic", "budget_arithmetic"),
            resulting_quantity=result_qty,
            new_total=new_total,
        )

    if op == "add":
        add_qty = decision.quantity if decision.quantity is not None else 1
        matching = next(
            (
                item for item in facts.lines
                if item.contributor == facts.actor
                and item.dish_id == target_dish_id
                and item.shared is False
            ),
            None,
        )
        resulting_qty = (matching.quantity if matching is not None else 0) + add_qty
        if resulting_qty > MAX_QUANTITY:
            return _blocked(decision, "quantity_out_of_range")
        new_total = current_total + target_dish.unit_price * add_qty
        cap_decision = _cap_check(decision, facts, new_total)
        if cap_decision is not None:
            return cap_decision
        return _hypothetical(
            decision,
            preconditions=("quantity_arithmetic", "budget_arithmetic"),
            resulting_quantity=resulting_qty,
            new_total=new_total,
        )

    # Line quantity operations.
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
    other_total = sum(
        item.line_total for item in facts.lines if item.line_id != target_line.line_id
    )
    new_total = other_total + target_dish.unit_price * resulting_qty
    cap_decision = _cap_check(decision, facts, new_total)
    if cap_decision is not None:
        return cap_decision
    return _hypothetical(
        decision,
        preconditions=("actor_ownership", "quantity_arithmetic", "budget_arithmetic"),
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
