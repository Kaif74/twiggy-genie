"""P3 pure deterministic compiler and policy dry-run.

Consumes immutable P2 resolution/context plus copied authoritative facts and
emits only inert ReadPlan/Clarify/Reject/Noop/WouldMutate data. It never calls
commerce, tools, DB/MCP/HTTP, never writes state or creates quote/challenge/
approval tokens, and never executes a cart or checkout operation.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from hashlib import sha256
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import genie.turn_types as tt
from genie import cart_actions as ca
from genie.duration import parse_duration
from genie.money import MoneyRange, money_action_residue, parse_money
from genie.state_resolver import Resolution, resolve_state
from genie.turn_context import (
    BrowseState,
    ImmutableTurnContext,
    OperationOrigin,
    SelectedEvidence,
    literal_budget_claims,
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
    diet: tt.Diet | None
    allergens: tuple[str, ...]
    unverified_food_restriction: bool
    max_eta_minutes: int | None = Field(ge=0, le=1440)

    @field_validator("allergens", mode="before")
    @classmethod
    def _allergens_tuple(cls, value):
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
    variant: str | None = Field(min_length=1, max_length=80)
    unit_price: int = Field(ge=0, le=MAX_MONEY)
    veg_type: Literal["veg", "nonveg", "egg"]
    allergens: tuple[str, ...]
    jain_friendly: bool
    available: bool
    open: bool
    spice_level: int = Field(ge=0, le=5)
    rating: float = Field(ge=0.0, le=5.0)
    restaurant_rating: float = Field(ge=0.0, le=5.0)
    eta_minutes: int = Field(ge=0, le=1440)
    city: str | None = Field(max_length=60)
    cuisine: str | None = Field(max_length=40)

    @field_validator("allergens", mode="before")
    @classmethod
    def _allergens_tuple(cls, value):
        return _as_tuple(value)

    @field_validator(
        "name", "restaurant", "restaurant_id", "variant", "allergens", "city", "cuisine"
    )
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
    shared: bool
    line_total: int = Field(ge=0, le=MAX_MONEY)
    restaurant: str = Field(min_length=1, max_length=80)
    variant: str | None = Field(min_length=1, max_length=80)


class MemberDiet(StrictModel):
    actor: str = Field(min_length=1, max_length=128)
    diet: tt.Diet | None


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
    member_diets_by_actor: tuple[MemberDiet, ...] = Field(default=(), max_length=20)
    menu_complete: bool = False
    delivery_city: str | None = Field(default=None, max_length=60)

    @field_validator("original_text")
    @classmethod
    def _valid_original(cls, value: str) -> str:
        return _safe_text(value)

    @field_validator(
        "lines", "menu", "group_member_diets", "member_diets_by_actor", mode="before"
    )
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
        member_ids = [item.actor for item in self.member_diets_by_actor]
        if len(member_ids) != len(set(member_ids)):
            raise ValueError("Member identities must be unique.")
        if self.delivery_city is not None:
            _safe_text(self.delivery_city)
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
        "add",
        "set_total",
        "increment",
        "decrement",
        "multiply",
        "remove",
        "swap",
        "budget_change",
        "clear_own",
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
    bound_resolution: Resolution | None = Field(default=None, exclude=True, repr=False)
    facts_fingerprint: str | None = Field(
        default=None, pattern=r"^[a-f0-9]{64}$", exclude=True, repr=False
    )

    @field_validator(
        "preconditions", "selected_evidence", "remaining_blockers", mode="before"
    )
    @classmethod
    def _preconditions_tuple(cls, value):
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


# The existing cart_actions and money/duration parsers already consume complete
# user clauses, not provider guesses. These adapters only add narrowly anchored
# references/scopes that the pure legacy helpers do not represent.
@dataclass(frozen=True)
class _Literal:
    operation: str
    dish_id: str | None = None
    line_id: str | None = None
    replacement_dish_id: str | None = None
    quantity: int | None = None
    factor: int | None = None
    budget_scope: str | None = None
    budget_change: str | None = None
    budget_amount: int | None = None
    money: MoneyRange | None = None
    eta: int | None = None


def _refuse(message="literal_action_not_grounded"):
    raise ca.GroundingError(message)


def _catalogue(facts):
    restaurants, dishes = {}, {}
    for dish in facts.menu:
        venue = {"name": dish.restaurant}
        if (
            dish.restaurant_id in restaurants
            and restaurants[dish.restaurant_id] != venue
        ):
            _refuse("inconsistent_venue_facts")
        restaurants[dish.restaurant_id] = venue
        name = dish.name
        if dish.variant and ca.norm(dish.variant) not in ca.norm(name):
            name = f"{name} ({dish.variant})"
        dishes[dish.dish_id] = {"name": name, "restaurant_id": dish.restaurant_id}
    return dishes, restaurants


def _known_order(text, facts):
    dishes, venues = _catalogue(facts)
    try:
        return ca.ground_order(text, dishes, venues)
    except ca.GroundingError:
        # A literal bare base name may identify several variants; retain all
        # candidate IDs and require a unique eligible exact result below.
        # The complete parser still consumes the entire command in both passes.
        bases = {
            did: {**d, "name": d["name"].split("(", 1)[0].strip()}
            for did, d in dishes.items()
        }
        if bases == dishes:
            raise
        return ca.ground_order(text, bases, venues)


def _origin_options(context):
    source = context.result_set
    if source is None and context.pending is not None:
        source = getattr(context.pending, "origin_result", None)
    return source


def _single_card(context, allowed=None):
    source = _origin_options(context)
    if source is None or context.result_issue is not None:
        _refuse("no_current_result")
    ids = [did for did in source.options if allowed is None or did in allowed]
    if len(ids) != 1 or ids[0] in context.retired_dish_ids:
        _refuse("ambiguous_reference")
    return ids[0]


def _line_for(context, facts, target, allowed=None):
    """Resolve literal names/IDs/whole aliases against only exact owned lines."""
    name = ca.subject(target or "")
    own = {x.line_id: x for x in facts.lines if x.contributor == facts.actor}
    visible = [x for x in context.visible_own_lines if x.line_id in own]
    if allowed is not None:
        visible = [x for x in visible if x.dish_id in allowed]
    if not name or re.fullmatch(ca._DEICTIC, name):
        matching = visible
    elif alias := re.fullmatch(r"(?:line\s+)?l([1-9]|1\d|20)", name):
        matching = [x for x in visible if x.alias.casefold() == "l" + alias[1]]
    elif ordinal := re.fullmatch(
        r"(?:the\s+)?(?:line\s+)?(first|second|third|last)(?:\s+(?:one|line))?", name
    ):
        # Positional line commands are not aliases for a displayed dish card.
        index = {"first": 0, "second": 1, "third": 2, "last": -1}[ordinal[1]]
        matching = (
            [visible[index]]
            if visible and -len(visible) <= index < len(visible)
            else []
        )
    else:
        name = re.sub(r"^(?:the|my)\s+", "", name).strip()
        matching = [
            x
            for x in visible
            if ca.line_matches_target({"name": x.label, "dish_id": x.dish_id}, name)
        ]
    if len(matching) != 1:
        _refuse("ambiguous_reference")
    item = matching[0]
    line = own[item.line_id]
    if item.dish_id != line.dish_id or item.quantity != line.quantity:
        _refuse("target_fact_mismatch")
    return line


_PRIVATE_END = re.compile(
    r"\s+(?:for me|for myself|just for me|mere liye|sirf mere liye)(?: please)?$"
)
# Exact scope words are rejected only on a group-cart command; avoid silently
# changing a customer's shared request to a private item.
_COLLECTIVE = re.compile(
    r"\b(?:shared|share|everyone|everybody|family|friends?|guests?|members?|group|"
    r"our|ours|we|us|all of us|for two|for [2-9]|for office|for the office|"
    r"sab|sabhi|sabke|sabko|hum|ham|humare|hamare|dono|donon)\b"
    r"|(?:सभी|सबके|हमारे|दोनों|ग्रुप|समूह)"
)


def _literal_budget(text, context, decision):
    """Use the shared exact P2 budget grammar and validated pending lineage.

    Current claims are independently grounded; only the canonical admitted
    question can supply a missing earlier scope/amount/operation. No model
    choice can fill an unproven value or change an explicit prior claim.
    """
    scope, change, amount = literal_budget_claims(text)
    if decision.pending_proof or decision.pending_lineage:
        question = context.pending
        if (
            question is None
            or getattr(question, "kind", None)
            not in ("which_budget_scope", "which_budget_amount")
            or decision.pending_proof != question.field_evidence
            or decision.pending_lineage != question.proof_chain
            or not question.proof_chain
            or all(x is None for x in (scope, change, amount))
        ):
            _refuse("budget_scope_missing")
        earlier = question.fields
        for current, prior in (
            (scope, earlier.budget_scope),
            (change, earlier.budget_change),
            (amount, earlier.budget_amount),
        ):
            if current is not None and prior is not None and current != prior:
                _refuse("literal_value_not_grounded")
        scope = scope or earlier.budget_scope
        change = change or earlier.budget_change
        amount = amount if amount is not None else earlier.budget_amount
    if scope is None:
        _refuse("budget_scope_missing")
    if change is None or amount is None:
        _refuse("literal_value_not_grounded")
    return _Literal(
        "budget_change", budget_scope=scope, budget_change=change, budget_amount=amount
    )


def _literal_action(text, context, facts, decision):
    """Ground one complete literal operation, independently of model roles.

    Any unsupported, multi-target, questioned, partial or conflicting command
    fails closed. Cart_actions owns full named add/quantity/choice syntax;
    only whole-clause adapters cover distinct decrement/remove/swap and budget
    shapes. The model-selected target is checked against actual literal entity
    or uniquely visible reference, never used to fill a missing word.
    """
    if decision.operation == "budget_change":
        return _literal_budget(text, context, decision)
    if ca.negative_action(text):
        _refuse("literal_negated")
    # Preserve restrictions after consuming numeric modifiers: read scope,
    # current exact price and ETA are checked on the whole candidate basket.
    duration = parse_duration(text)
    price = parse_money(text)
    if duration.error or price.error:
        _refuse("literal_value_not_grounded")
    s = ca.subject(duration.masked() if duration.spans else text)
    if facts.is_group and _COLLECTIVE.search(s):
        _refuse("shared_scope_uncertain")
    s = _PRIVATE_END.sub("", s)
    # The money parser removes only recognized money spans. Remaining text
    # must still match a complete command; arbitrary suffixes don't disappear.
    try:
        residue = ca.subject(money_action_residue(s))
    except ValueError:
        _refuse("literal_value_not_grounded")
    kw = {"money": price.money, "eta": duration.maximum}
    # No explicit count: the exact displayed result quantity is authoritative
    # for "add it", while "add one" is an explicit quantity.
    ref = ca.choice_reference(residue)
    if ref is not None and ref.shared:
        _refuse("shared_scope_uncertain")
    if ref is not None and ref.dish_id:
        if not re.match(r"^(?:please\s+|actually\s+|now\s+)*(?:add|order)\s+", residue):
            _refuse("literal_action_not_grounded")
        return _Literal("add", dish_id=ref.dish_id, quantity=1, **kw)
    if ref is not None and ref.index is not None:
        if not re.match(
            r"^(?:please\s+|actually\s+|now\s+)*(?:(?:can|could) you\s+)?(?:add|order|get me)\s+",
            residue,
        ):
            _refuse("literal_action_not_grounded")
        source = _origin_options(context)
        if (
            source is None
            and context.result_issue is None
            and residue in ("add it", "add one")
        ):
            line = _line_for(context, facts, "")
            return _Literal(
                "add", dish_id=line.dish_id, line_id=line.line_id, quantity=1, **kw
            )
        if source is None or context.result_issue is not None:
            _refuse("no_current_result")
        if residue in ("add it", "add one"):
            did = _single_card(context)
            qty = source.quantity if residue == "add it" else 1
        else:
            if ref.requires_two and len(source.options) != 2:
                _refuse("ambiguous_reference")
            if not -len(source.options) <= ref.index < len(source.options):
                _refuse("ambiguous_reference")
            did, qty = source.options[ref.index], source.quantity
            if did in context.retired_dish_ids:
                _refuse("stale_result_reference")
        return _Literal("add", dish_id=did, quantity=qty, **kw)
    # Explicit counted deictic add, never choose an ordinal from arbitrary
    # text. Reuse the legacy whole number grammar.
    match = re.fullmatch(
        r"(?:(?:please|actually|now)\s+)*add\s+(?P<count>"
        + ca._AMOUNT
        + r")\s+(?:(?:of\s+)?(?:it|this|that|them)|more)(?: please)?",
        residue,
    )
    if match:
        qty = ca._amount(match["count"])
        if residue.endswith("more") or (
            _origin_options(context) is None and context.result_issue is None
        ):
            line = _line_for(context, facts, "")
            return _Literal(
                "add", dish_id=line.dish_id, line_id=line.line_id, quantity=qty, **kw
            )
        return _Literal("add", dish_id=_single_card(context), quantity=qty, **kw)
    # Existing exact set/increment/multiply helper. "increase/decrease TO"
    # means SET_TOTAL; "reduce BY" means a decrement. Canonicalize only a
    # full recognized clause, reusing its quantity parsing.
    q = ca.quantity_operation(residue)
    if hindi := re.fullmatch(r"iski quantity (ek|do|teen|[1-9]) kar (?:do|dena)", residue):
        q = ca.QuantityOperation(ca.Operation.SET_TOTAL, "", int({"ek": "1", "do": "2", "teen": "3"}.get(hindi[1], hindi[1])))
    elif residue in {"one more", "ek aur daal do", "ek aur dal do"}:
        q = ca.QuantityOperation(ca.Operation.INCREMENT, "", 1)
    operation = q.operation.value if q else None
    extra_q = re.fullmatch(
        r"(?:(?:please|actually|now)\s+)*(?P<verb>increase|raise|reduce|decrease|lower)\s+"
        r"(?P<target>.+?)\s+(?P<relation>to|by)\s+(?P<count>"
        + ca._AMOUNT
        + r")(?: please)?",
        residue,
    )
    if extra_q:
        relation, verb = extra_q["relation"], extra_q["verb"]
        if relation == "to":
            q = ca.quantity_operation(
                "make " + extra_q["target"] + " " + extra_q["count"]
            )
            operation = "set_total"
        elif verb in ("reduce", "decrease", "lower"):
            q = ca.quantity_operation(
                "increase " + extra_q["target"] + " by " + extra_q["count"]
            )
            operation = "decrement"
        else:
            q = ca.quantity_operation(
                "increase " + extra_q["target"] + " by " + extra_q["count"]
            )
            operation = "increment"
    multiply = re.fullmatch(
        r"(?:(?:please|actually|now)\s+)*multiply\s+(.+?)\s+by\s+("
        + ca._AMOUNT
        + r")(?: please)?",
        residue,
    )
    if multiply:
        q = ca.QuantityOperation(
            ca.Operation.MULTIPLY, multiply[1], ca._amount(multiply[2])
        )
        operation = "multiply"
    if q is not None:
        line = _line_for(context, facts, q.target)
        return _Literal(
            operation,
            dish_id=line.dish_id,
            line_id=line.line_id,
            quantity=q.amount if operation != "multiply" else None,
            factor=q.amount if operation == "multiply" else None,
            **kw,
        )
    # Bounded remove and swap. A counted removal is a decrement, not deletion.
    remove = re.fullmatch(
        r"(?:(?:please|actually|now)\s+)*(?:remove|delete)\s+(.+?)(?:\s+from the cart)?(?: please)?",
        residue,
    )
    if remove:
        target = remove[1]
        count = re.fullmatch(r"(" + ca._AMOUNT + r")\s+(?:of\s+)?(.+)", target)
        line = _line_for(context, facts, count[2] if count else target)
        return _Literal(
            "decrement" if count else "remove",
            dish_id=line.dish_id,
            line_id=line.line_id,
            quantity=ca._amount(count[1]) if count else None,
            **kw,
        )
    swap = re.fullmatch(
        r"(?:(?:please|actually|now)\s+)*(?:swap|replace|change)\s+(.+?)\s+(?:for|with|to)\s+(.+?)(?: please)?",
        s,
    )
    if swap:
        line = _line_for(context, facts, swap[1])
        order = _known_order("add " + swap[2], facts)
        if order.ranked or order.operation != ca.Operation.ADD or order.quantity != 1:
            _refuse("literal_action_not_grounded")
        did = _single_card(context, order.dish_ids)
        return _Literal(
            "swap",
            dish_id=line.dish_id,
            line_id=line.line_id,
            replacement_dish_id=did,
            **kw,
        )
    # Finally exact full named add. No broad delegated meal/ranking authority
    # in this phase; no implicit appetite or read-only phrase may add.
    if not re.match(
        r"^(?:(?:please|actually|now)\s+)*(?:(?:can|could|would) you\s+)?"
        r"(?:add|order|get me|i (?:would like|want) to (?:add|order))\s+",
        s,
    ):
        _refuse("literal_action_not_grounded")
    order = _known_order(s, facts)
    if order.ranked:
        _refuse("literal_target_not_grounded")
    if (
        order.operation == ca.Operation.INCREMENT
        or _origin_options(context) is None
        and decision.target_line_id is not None
    ):
        line = _line_for(context, facts, "", allowed=order.dish_ids)
        operation = "add" if decision.operation == "add" else order.operation.value
        return _Literal(
            operation,
            dish_id=line.dish_id,
            line_id=line.line_id,
            quantity=order.quantity,
            **kw,
        )
    if order.operation != ca.Operation.ADD:
        _refuse("literal_action_not_grounded")
    direct_codes = {
        value.upper()
        for value in re.findall(r"(?<!\w)d\d{4}(?!\w)", residue, re.IGNORECASE)
    }
    if len(direct_codes) == 1 and direct_codes == set(order.dish_ids):
        did = next(iter(direct_codes))
    else:
        did = _single_card(context, order.dish_ids)
    return _Literal("add", dish_id=did, quantity=order.quantity, **kw)


def _bind_literal(decision, literal, facts):
    """Compare server-resolved action to verified literal, then use its values."""
    if decision.operation != literal.operation:
        _refuse("literal_operation_not_grounded")
    if literal.operation == "budget_change":
        if decision.budget_scope != literal.budget_scope:
            _refuse("budget_scope_missing")
        if (
            decision.budget_change != literal.budget_change
            or decision.budget_amount != literal.budget_amount
        ):
            _refuse("literal_value_not_grounded")
        return decision
    if (
        decision.target_dish_id != literal.dish_id
        or decision.target_line_id != literal.line_id
        or decision.replacement_dish_id != literal.replacement_dish_id
    ):
        _refuse("literal_target_not_grounded")
    if decision.quantity is not None and decision.quantity != literal.quantity:
        _refuse("literal_value_not_grounded")
    if decision.factor != literal.factor:
        _refuse("literal_value_not_grounded")
    if literal.operation == "add" and literal.line_id:
        line = next((x for x in facts.lines if x.line_id == literal.line_id), None)
        if line is None or line.shared:
            _refuse("shared_scope_uncertain")
    # A missing model count can never create an arbitrary mutation quantity.
    # The complete literal parser found either a true explicit count, or the
    # retained exact result quantity, or the existing add-one default.
    return decision.model_copy(update={"quantity": literal.quantity})


def _facts_fingerprint(facts):
    canonical = json.dumps(
        facts.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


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
        "current_scope",
        "current_generation",
        "current_revision",
        "current_policy",
        "literal_evidence",
        "policy_checked",
        "atomic_receipt",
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
    return decision_origin is not None and decision_origin == context_origin


def _scope_issue(
    context: ImmutableTurnContext, facts: AuthoritativeFacts, *, require_versions: bool
) -> str | None:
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
        if (
            context_value is not None
            and facts_value is not None
            and context_value != facts_value
        ):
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
    contributor: str | None = None,
) -> list[str]:
    blockers = []
    if set(facts.rules.allergens).intersection(dish.allergens):
        blockers.append("food_policy_conflict_allergen")
    if not _eligible(dish, facts.rules.diet):
        blockers.append("food_policy_conflict_diet")
    if check_actor_diet and not _eligible(dish, facts.actor_diet):
        blockers.append("food_policy_conflict_diet")
    member_diets = {x.actor: x.diet for x in facts.member_diets_by_actor}
    if facts.is_group and contributor is not None and contributor != facts.actor:
        if contributor not in member_diets:
            blockers.append("insufficient_member_policy_facts")
        elif not _eligible(dish, member_diets[contributor]):
            blockers.append("food_policy_conflict_diet")
    if shared and facts.is_group:
        if not member_diets:
            blockers.append("insufficient_member_policy_facts")
        elif not all(_eligible(dish, diet) for diet in member_diets.values()):
            blockers.append("food_policy_conflict_diet")
        if facts.group_member_diets and not all(
            _eligible(dish, diet) for diet in facts.group_member_diets
        ):
            blockers.append("food_policy_conflict_diet")
    if facts.delivery_city is None or dish.city is None:
        blockers.append("insufficient_delivery_facts")
    elif facts.delivery_city.casefold() != dish.city.casefold():
        blockers.append("delivery_city_mismatch")
    return blockers


def _frame_blocker(
    frame: BrowseState | None,
    dish: CompileDish,
    *,
    new_total: int,
    menu: dict[str, CompileDish],
    context: ImmutableTurnContext,
    current_total: int = 0,
) -> str | None:
    if frame is None:
        return None
    if not context.memory_enabled and (
        frame.history_mode is not None or frame.exclude_last
    ):
        return "memory_disabled"
    money = frame.money
    if money is None and frame.spend is not None:
        value = new_total
        if value > frame.spend:
            return "origin_filter_mismatch"
    if money is not None:
        value = (
            dish.unit_price
            if money.scope == "unit"
            else max(0, new_total - current_total)
            if money.scope == "remaining"
            else new_total
        )
        if money.minimum is not None and (
            value < money.minimum
            or (value == money.minimum and not money.minimum_inclusive)
        ):
            return "origin_filter_mismatch"
        if money.maximum is not None and (
            value > money.maximum
            or (value == money.maximum and not money.maximum_inclusive)
        ):
            return "origin_filter_mismatch"
    if frame.topic_status != "resolved" or frame.rating_pending is not None:
        return "origin_filter_mismatch"
    if frame.history_mode is not None or frame.exclude_last:
        # This pure bounded menu snapshot does not prove fresh delivered
        # history eligibility. Do not infer authority from stale ranking.
        return "insufficient_history_facts"
    eta_max = min(
        (x for x in (frame.minutes, frame.maximum_minutes) if x is not None),
        default=None,
    )
    if eta_max is not None and dish.eta_minutes > eta_max:
        return "origin_filter_mismatch"
    if frame.minimum_minutes is not None and dish.eta_minutes < frame.minimum_minutes:
        return "origin_filter_mismatch"
    if frame.city is not None and (dish.city or "").casefold() != frame.city.casefold():
        return "origin_filter_mismatch"
    if frame.cuisine and (dish.cuisine or "").casefold() != frame.cuisine.casefold():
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
    if frame.excluded_dish and ca.norm(frame.excluded_dish) in (
        ca.norm(dish.name),
        ca.norm(dish.name.split("(", 1)[0]),
    ):
        return "origin_filter_mismatch"
    if frame.excluded_restaurant and frame.excluded_restaurant.casefold() in (
        dish.restaurant.casefold(),
        dish.restaurant_id.casefold(),
    ):
        return "origin_filter_mismatch"
    if (
        frame.excluded_cheapest_price is not None
        and dish.unit_price == frame.excluded_cheapest_price
    ):
        return "origin_filter_mismatch"
    if frame.exclude_cheapest:
        # Only the authoritative origin floor can establish the exact
        # exclusion; the copied menu may be incomplete or unfiltered.
        if frame.excluded_cheapest_price is None:
            return "insufficient_ranking_facts"
        if dish.unit_price <= frame.excluded_cheapest_price:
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
        blockers.extend(
            _dish_food_blockers(
                facts,
                dish,
                shared=item.shared,
                check_actor_diet=item.contributor == facts.actor,
                contributor=item.contributor,
            )
        )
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
    if facts.hard_cap is None and facts.saved_budget is None:
        blockers.append("budget_facts_unavailable")
    frame_reason = _frame_blocker(
        frame,
        target_dish,
        new_total=new_total,
        menu=menu,
        context=context,
        current_total=sum(item.line_total for item in facts.lines),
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
        if (
            isinstance(authoritative_facts, AuthoritativeFacts)
            or type(authoritative_facts) is dict
        ):
            facts = validate_internal(AuthoritativeFacts, authoritative_facts)
        else:
            return _reject("invalid_input")
    except Exception:  # noqa: BLE001 - invalid facts fail closed
        return _reject("invalid_input")

    decision = resolution.decision
    if decision.kind == "reject":
        return _reject(decision.reason)
    try:
        if (
            resolution.origin != context.origin
            or resolution.proposal is None
            or resolution.utterance_digest
            != sha256(facts.original_text.encode("utf-8")).hexdigest()
        ):
            return _reject("invalid_origin")
        canonical = resolve_state(resolution.proposal, context, facts.original_text)
        if canonical != resolution:
            return _reject("stale_plan_evidence")
        result = _compile_verified(canonical, context, facts)
        if isinstance(result, CompileWouldMutate) and result.status == "hypothetical":
            # Exclude private proof from model/telemetry serialization; P7
            # receives the intact typed server-only object and recompiles.
            result = result.model_copy(
                update={
                    "bound_resolution": canonical,
                    "facts_fingerprint": _facts_fingerprint(facts),
                }
            )
        return result
    except Exception:  # noqa: BLE001 - malformed internal proof cannot authorize
        return _reject("invalid_input")


def _compile_verified(resolution, context, facts) -> CompileDecision:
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
    if (
        decision.origin.result_id is not None
        and decision.origin.result_id != context.origin.result_id
    ):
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
        "add",
        "set_total",
        "increment",
        "decrement",
        "multiply",
        "remove",
        "swap",
        "budget_change",
        "clear_own",
    }:
        return _reject("unsupported_action")
    if decision.status == "blocked":
        reason = decision.blocked_reason or "action_blocked"
        return _blocked(decision, reason, remaining_blockers=(reason,))
    if facts.closed:
        return _reject("closed_cart")
    if facts.is_group and not facts.is_member:
        return _reject("role_not_permitted")

    if decision.operation == "clear_own":
        return _blocked(decision, "clear_own_not_enabled")
    try:
        literal = _literal_action(facts.original_text, context, facts, decision)
        decision = _bind_literal(decision, literal, facts)
    except ca.GroundingError as exc:
        # Never expose parser exception text (it can contain untrusted input).
        reason = str(exc)
        if reason in (
            "budget_scope_missing",
            "literal_value_not_grounded",
            "shared_scope_uncertain",
            "ambiguous_reference",
        ):
            return _clarify(
                reason, "budget_scope" if reason == "budget_scope_missing" else "target"
            )
        return _clarify("literal_action_not_grounded", "target")
    except (ValueError, TypeError):
        return _clarify("literal_action_not_grounded", "target")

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
        if (
            decision.origin_generation is not None
            and decision.origin_generation != context.generation
        ):
            return _reject("stale_result_reference")
        if (
            decision.origin_cart_revision is not None
            and decision.origin_cart_revision != context.cart_revision
        ):
            return _reject("stale_result_reference")
        if decision.source_frame is not None and source.frame != decision.source_frame:
            return _reject("stale_result_reference")
        # Same-chat inherited query/cuisine slots are not personalized
        # history. Only actual history/epoch dependence is invalidated by a
        # disabled memory setting, independently of ordinary context retention.
        if source.personalization_epoch is not None and (
            not context.memory_enabled
            or source.personalization_epoch != context.memory_epoch
        ):
            return _reject("memory_disabled")
        if (
            not context.memory_enabled
            and source.frame is not None
            and (source.frame.history_mode is not None or source.frame.exclude_last)
        ):
            return _reject("memory_disabled")
        if (
            decision.origin_quantity is not None
            and source.quantity != decision.origin_quantity
        ):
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
        if (
            decision.target_dish_id is not None
            and decision.target_dish_id != target_line.dish_id
        ):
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
            remaining_blockers.extend(
                _dish_food_blockers(
                    facts,
                    dish,
                    shared=item.shared,
                    check_actor_diet=item.contributor == facts.actor,
                    contributor=item.contributor,
                )
            )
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
                item.value
                for item in decision.selected_evidence
                if item.slot == "budget_change"
            ),
            None,
        )
        # A scope-only answer has no verb. _literal_budget has already
        # validated the prior question, its lineage and its original verb.
        if (evidence_change == "unspecified" and decision.pending_proof
                and decision.pending_lineage and context.pending is not None
                and context.pending.fields.budget_change == decision.budget_change):
            evidence_change = decision.budget_change
        if decision.budget_change not in ("set", "raise_by", "lower_by") or (
            evidence_change is not None
            and evidence_change not in ("set", "raise_by", "lower_by")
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
        if facts.hard_cap is None and facts.saved_budget is None:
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
                "role_authority",
                "budget_arithmetic",
                *extra_preconditions,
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
        if (
            decision.target_dish_id is not None
            and decision.target_dish_id != target_line.dish_id
        ):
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
        or ca.norm(shown.label) != ca.norm(effective_dish.name)
    ):
        return _blocked(decision, "target_fact_mismatch")

    if op == "add":
        add_qty = decision.quantity if decision.quantity is not None else 1
        matching = [
            item
            for item in facts.lines
            if item.contributor == facts.actor
            and item.dish_id == target_dish_id
            and item.shared is False
        ]
        if len(matching) > 1:
            return _reject("ambiguous_commerce_lines")
        matching_line = matching[0] if matching else None
        if decision.target_line_id is not None and (
            matching_line is None or matching_line.line_id != decision.target_line_id
        ):
            return _reject("target_fact_mismatch")
        resulting_qty = (
            matching_line.quantity if matching_line is not None else 0
        ) + add_qty
        if resulting_qty > MAX_QUANTITY:
            return _blocked(decision, "quantity_out_of_range")
        new_total = current_total + target_dish.unit_price * add_qty
        preconditions = ("quantity_arithmetic", "budget_arithmetic")
        replacement_line = None
    elif op == "swap":
        result_qty = (
            decision.quantity if decision.quantity is not None else target_line.quantity
        )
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
    if literal.money is not None:
        m = literal.money
        value = (
            effective_dish.unit_price
            if m.scope == "unit"
            else max(0, new_total - current_total)
            if m.scope == "remaining"
            else new_total
        )
        if (m.maximum is not None and value > m.maximum) or (
            m.minimum is not None and value < m.minimum
        ):
            blockers.append("literal_money_mismatch")
    if literal.eta is not None:
        candidate_eta = max(
            [effective_dish.eta_minutes]
            + [
                menu[x.dish_id].eta_minutes
                for x in facts.lines
                if replacement_line is None or x.line_id != replacement_line[0]
            ],
        )
        if candidate_eta > literal.eta:
            blockers.append("literal_eta_mismatch")
    # The existing cart-action suffix parser only accepts bounded ingredient
    # label syntax. It is not a new food declaration engine. Require supported
    # literal restrictions already reflected in the authoritative rules and
    # decline unknown ingredient labels until the safety gate resolves them.
    text = ca.subject(facts.original_text)
    known = {
        "milk": "dairy",
        "dairy": "dairy",
        "peanut": "peanut",
        "peanuts": "peanut",
        "tree nut": "tree_nut",
        "tree nuts": "tree_nut",
        "tree-nut": "tree_nut",
        "tree-nuts": "tree_nut",
        "gluten": "gluten",
        "egg": "egg",
        "eggs": "egg",
        "shellfish": "shellfish",
        "soy": "soy",
        "soya": "soy",
    }
    for match in ca._FOOD_FILTER.finditer(text):
        clause = re.sub(r"^(?:with no|without|no|avoid)\s+", "", match[0])
        labels = [known.get(x.strip()) for x in clause.split(" and ")]
        if None in labels or not set(labels) <= set(facts.rules.allergens):
            blockers.append("literal_restriction_unverified")
    if re.search(
        r"\b(?:vegetarian|veg|jain|eggetarian)\s+only\b|\bi am (?:vegetarian|veg|jain|eggetarian)\b",
        text,
    ):
        diet = (
            "jain"
            if "jain" in text
            else "eggetarian"
            if "eggetarian" in text
            else "veg"
        )
        if not _eligible(effective_dish, diet):
            blockers.append("food_policy_conflict_diet")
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
    limits = [
        value for value in (facts.saved_budget, facts.hard_cap) if value is not None
    ]
    if not limits:
        return _blocked(decision, "budget_facts_unavailable", new_total=new_total)
    fresh_cap = min(limits)
    if new_total > fresh_cap:
        return _blocked(decision, "effective_budget_exceeded", new_total=new_total)
    return None
