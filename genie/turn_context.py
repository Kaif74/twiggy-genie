"""P2 pure immutable turn-context projection and strict dialogue-state models.

This module is pure computation. It reads a deep-copied admitted snapshot and
rebuilds strict, frozen local copies of legacy browse/result/pending/focus
state. It never imports DB, MCP, web, LangGraph, catalogue/commerce or provider
configuration, never writes state and never executes a tool.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_serializer,
    field_validator,
    model_validator,
)

import genie.turn_types as tt

PENDING_TTL_SECONDS = 300
RESULT_TTL_SECONDS = 300
MAX_RETIRED_DISH_IDS = 100
MAX_ATTEMPTS = 3
MAX_MONEY = 1_000_000
DISH_CODE_RE = r"^D\d{4}$"
OPTION_ALIAS_RE = r"^O[1-3]$"
LINE_ALIAS_RE = r"^L(?:[1-9]|1\d|20)$"
QUESTION_ID_RE = r"^q3_[0-9a-f]{24}$"


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False,
    )


def _safe_text(value: str) -> str:
    if not value.strip():
        raise ValueError("Text must not be blank.")
    for ch in value:
        if ch == "\x00" or ord(ch) < 32:
            raise ValueError("Text contains unsupported control characters.")
    return value


def _as_float(value):
    if type(value) is int:
        return float(value)
    if type(value) is float:
        return value
    raise ValueError("A finite numeric timestamp is required.")


def _as_optional_float(value):
    if value is None:
        return None
    return _as_float(value)


def _as_tuple(value):
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    raise ValueError("A list or tuple is required.")


def _digest_json(value) -> str:
    canonical = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf8")
    return hashlib.sha256(canonical).hexdigest()


# ---------------------------------------------------------------------------
# Pure mirrors of legacy browse/result/focus shapes


class BrowseMoney(StrictModel):
    minimum: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    maximum: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    scope: Literal["total", "unit", "remaining"] = "total"
    minimum_inclusive: bool = Field(default=True, exclude=True)
    maximum_inclusive: bool = Field(default=True, exclude=True)

    @model_validator(mode="after")
    def _ordered(self):
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("The minimum exceeds the maximum.")
        return self


LegacyBrowseSlot = Literal[
    "query",
    "cuisine",
    "topic_status",
    "restaurant",
    "spend",
    "money",
    "add_on",
    "quantity",
    "spice",
    "min_spice",
    "max_spice",
    "min_dish_rating",
    "max_dish_rating",
    "min_restaurant_rating",
    "max_restaurant_rating",
    "rating_pending",
    "exclude_cheapest",
    "ranking",
    "excluded_cheapest_price",
    "minutes",
    "diet",
    "city",
    "history_mode",
    "exclude_last",
    "excluded_restaurant",
    "excluded_dish",
]


class BrowseProvenance(StrictModel):
    slot: LegacyBrowseSlot
    source: Literal["explicit", "inherited"]


class BrowseState(StrictModel):
    query: str = Field(default="", max_length=90)
    topic_status: Literal["resolved", "unavailable", "unresolved"] = "resolved"
    cuisine: str = Field(default="", max_length=40)
    restaurant: str = Field(default="", max_length=80)
    spend: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    money: BrowseMoney | None = None
    add_on: bool = False
    quantity: int = Field(default=1, ge=1, le=100)
    spice: Literal["mild", "spicy", "any"] = "any"
    language: Literal["en", "hi"] = "en"
    lowest_total: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    minutes: int | None = Field(default=None, ge=0, le=1440)
    min_spice: int | None = Field(default=None, ge=0, le=5)
    max_spice: int | None = Field(default=None, ge=0, le=5)
    min_dish_rating: float | None = Field(default=None, ge=0, le=5)
    max_dish_rating: float | None = Field(default=None, ge=0, le=5, exclude=True)
    min_restaurant_rating: float | None = Field(default=None, ge=0, le=5)
    max_restaurant_rating: float | None = Field(default=None, ge=0, le=5, exclude=True)
    rating_pending: Literal["dish", "restaurant", "unspecified"] | None = None
    exclude_cheapest: bool = False
    ranking_mode: Literal["default", "cheapest", "highest_rating", "fastest"] | None = Field(
        default=None, exclude=True
    )
    excluded_cheapest_price: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    diet: Literal["veg", "nonveg", "eggetarian", "jain"] | None = None
    city: str | None = Field(default=None, max_length=60)
    restaurant_id: str | None = Field(default=None, max_length=12)
    excluded_restaurant: str | None = Field(default=None, max_length=80)
    excluded_dish: str | None = Field(default=None, max_length=90)
    history_mode: Literal["usual", "last", "untried", "favorite"] | None = None
    exclude_last: bool = False
    venues: tuple[str, ...] = Field(default=(), max_length=3)
    provenance: tuple[BrowseProvenance, ...] = Field(default=(), max_length=22)

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy(cls, value):
        if not isinstance(value, dict):
            return value
        data = copy.deepcopy(value)
        if data.get("min_spice") is None and data.get("max_spice") is None:
            if data.get("spice") == "spicy":
                data["min_spice"] = 4
            elif data.get("spice") == "mild":
                data["max_spice"] = 2
        provenance = data.get("provenance")
        if isinstance(provenance, dict):
            data["provenance"] = tuple(
                {"slot": slot, "source": source}
                for slot, source in sorted(provenance.items())
            )
        venues = data.get("venues")
        if isinstance(venues, list):
            data["venues"] = tuple(venues)
        return data

    @field_validator("venues")
    @classmethod
    def _valid_venues(cls, value):
        for item in value:
            if type(item) is not str or len(item) > 80 or not item.strip():
                raise ValueError("Invalid venue name.")
        return value

    @field_validator(
        "min_dish_rating", "max_dish_rating",
        "min_restaurant_rating", "max_restaurant_rating",
        mode="before",
    )
    @classmethod
    def _rating_float(cls, value):
        return _as_optional_float(value)

    @field_validator("query", "cuisine", "restaurant", "city", "restaurant_id",
                     "excluded_restaurant", "excluded_dish")
    @classmethod
    def _safe_optional_text(cls, value):
        if value is None or value == "":
            return value
        return _safe_text(value)

    @field_validator("provenance")
    @classmethod
    def _unique_provenance(cls, value):
        slots = [entry.slot for entry in value]
        if len(slots) != len(set(slots)):
            raise ValueError("Provenance slots must be unique.")
        return value

    @field_serializer("provenance")
    def _serialize_provenance(self, value):
        return {entry.slot: entry.source for entry in value}

    def _source(self, *keys) -> Literal["explicit", "inherited"]:
        for entry in self.provenance:
            if entry.slot in keys:
                return entry.source
        return "explicit"

    def to_minimal(self) -> tt.BrowseContext:
        slots = []
        if self.query:
            slots.append(("query", self._source("query")))
        if self.cuisine:
            slots.append(("cuisine", self._source("cuisine")))
        if self.topic_status != "resolved" or any(
            entry.slot == "topic_status" for entry in self.provenance
        ):
            slots.append(("topic_status", self._source("topic_status")))
        money = None
        if self.money is not None:
            money = tt.MoneyConstraint(
                minimum=self.money.minimum,
                maximum=self.money.maximum,
                scope=self.money.scope,
                minimum_inclusive=self.money.minimum_inclusive,
                maximum_inclusive=self.money.maximum_inclusive,
            )
            slots.append(("money", self._source("money", "spend")))
        elif self.spend is not None:
            money = tt.MoneyConstraint(maximum=self.spend, scope="total")
            slots.append(("money", self._source("money", "spend")))
        quantity = None
        has_quantity_prov = any(entry.slot == "quantity" for entry in self.provenance)
        if self.quantity != 1 or has_quantity_prov:
            quantity = self.quantity
            slots.append((
                "quantity",
                self._source("quantity") if has_quantity_prov else "explicit",
            ))
        duration = None
        if self.minutes is not None and 1 <= self.minutes <= 1440:
            duration = tt.DurationConstraint(maximum_minutes=self.minutes)
            slots.append(("duration", self._source("minutes")))
        dish_rating = None
        if self.min_dish_rating is not None or self.max_dish_rating is not None:
            dish_rating = tt.RatingBound(
                minimum=self.min_dish_rating,
                maximum=self.max_dish_rating,
            )
            slots.append((
                "dish_rating",
                self._source("dish_rating", "min_dish_rating", "max_dish_rating"),
            ))
        restaurant_rating = None
        if self.min_restaurant_rating is not None or self.max_restaurant_rating is not None:
            restaurant_rating = tt.RatingBound(
                minimum=self.min_restaurant_rating,
                maximum=self.max_restaurant_rating,
            )
            slots.append((
                "restaurant_rating",
                self._source(
                    "restaurant_rating", "min_restaurant_rating", "max_restaurant_rating"
                ),
            ))
        spice = None
        if (
            self.spice in ("mild", "spicy")
            or self.min_spice is not None
            or self.max_spice is not None
        ):
            level = self.spice if self.spice in ("mild", "spicy") else None
            spice = tt.SpiceConstraint(
                level=level,
                minimum=self.min_spice,
                maximum=self.max_spice,
            )
            slots.append(("spice", self._source("spice", "min_spice", "max_spice")))
        diet = None
        if self.diet is not None:
            diet = self.diet
            slots.append(("diet", self._source("diet")))
        venue = self.restaurant or None
        if venue is not None:
            slots.append(("venue", self._source("restaurant")))
        ranking = None
        if self.ranking_mode is not None or self.exclude_cheapest:
            mode = self.ranking_mode or "default"
            exclude = True if self.exclude_cheapest and mode != "cheapest" else None
            ranking = tt.RankingConstraint(mode=mode, exclude_cheapest=exclude)
            slots.append(("ranking", self._source("ranking", "exclude_cheapest")))
        if self.excluded_cheapest_price is not None:
            slots.append(("excluded_cheapest_price", self._source("excluded_cheapest_price")))
        legacy = None
        legacy_values = {
            "spend": self.spend,
            "add_on": self.add_on if (self.add_on or any(e.slot == "add_on" for e in self.provenance)) else None,
            "lowest_total": self.lowest_total,
            "minutes": self.minutes,
            "rating_pending": self.rating_pending,
            "city": self.city,
            "excluded_dish": self.excluded_dish,
            "history_mode": self.history_mode,
            "exclude_last": self.exclude_last if (self.exclude_last or any(e.slot == "exclude_last" for e in self.provenance)) else None,
            "venues": self.venues,
            "language": self.language if (self.language != "en" or any(e.slot == "language" for e in self.provenance)) else None,
            "restaurant_id": self.restaurant_id,
            "excluded_restaurant": self.excluded_restaurant,
        }
        if any(
            value not in (None, (), False)
            for value in legacy_values.values()
        ):
            legacy = tt.LegacyBrowseResidual(**legacy_values)
        provenance = [
            tt.SlotProvenance(slot=slot, source=source)
            for slot, source in dict(slots).items()
        ]
        return tt.BrowseContext(
            query=self.query,
            cuisine=self.cuisine or None,
            topic_status=self.topic_status,
            money=money,
            quantity=quantity,
            duration=duration,
            dish_rating=dish_rating,
            restaurant_rating=restaurant_rating,
            spice=spice,
            diet=diet,
            venue=venue,
            ranking=ranking,
            excluded_cheapest_price=self.excluded_cheapest_price,
            legacy=legacy,
            provenance=provenance,
        )


class CardSnapshot(StrictModel):
    dish_id: str = Field(pattern=DISH_CODE_RE)
    label: str = Field(min_length=1, max_length=90)
    restaurant: str = Field(min_length=1, max_length=80)
    unit_price: int = Field(ge=0, le=MAX_MONEY)
    eta_minutes: int = Field(ge=1, le=1440)
    quantity: int = Field(ge=1, le=100)
    variant: str | None = Field(default=None, min_length=1, max_length=80)
    currency: Literal["INR"] = "INR"

    @field_validator("label", "restaurant", "variant")
    @classmethod
    def _safe_card_text(cls, value):
        return None if value is None else _safe_text(value)


class OwnLineSnapshot(StrictModel):
    line_id: str = Field(min_length=1, max_length=128)
    dish_id: str = Field(pattern=DISH_CODE_RE)
    label: str = Field(min_length=1, max_length=90)
    quantity: int = Field(ge=1, le=100)
    line_total: int = Field(ge=0, le=MAX_MONEY)
    variant: str | None = Field(default=None, min_length=1, max_length=80)
    restaurant: str | None = Field(default=None, min_length=1, max_length=80)
    currency: Literal["INR"] = "INR"

    @field_validator("label", "variant", "restaurant")
    @classmethod
    def _safe_line_text(cls, value):
        return None if value is None else _safe_text(value)


class ProjectedOption(StrictModel):
    alias: str = Field(pattern=OPTION_ALIAS_RE)
    dish_id: str = Field(pattern=DISH_CODE_RE)
    label: str = Field(min_length=1, max_length=90)
    restaurant: str = Field(min_length=1, max_length=80)
    unit_price: int = Field(ge=0, le=MAX_MONEY)
    eta_minutes: int = Field(ge=1, le=1440)
    quantity: int = Field(ge=1, le=100)
    variant: str | None = Field(default=None, min_length=1, max_length=80)
    currency: Literal["INR"] = "INR"


class ProjectedOwnLine(StrictModel):
    alias: str = Field(pattern=LINE_ALIAS_RE)
    line_id: str = Field(min_length=1, max_length=128)
    dish_id: str = Field(pattern=DISH_CODE_RE)
    label: str = Field(min_length=1, max_length=90)
    quantity: int = Field(ge=1, le=100)
    line_total: int = Field(ge=0, le=MAX_MONEY)
    variant: str | None = Field(default=None, min_length=1, max_length=80)
    currency: Literal["INR"] = "INR"


class ResultSetState(StrictModel):
    id: str = Field(min_length=1, max_length=128)
    options: tuple[str, ...] = Field(min_length=1, max_length=3)
    generation: int = Field(ge=0)
    origin_revision: int = Field(ge=0)
    cart_revision: int = Field(ge=0)
    quantity: int = Field(ge=1, le=100)
    spend: int | None = Field(ge=0, le=MAX_MONEY)
    frame: BrowseState | None = None
    expires: float
    personalization_epoch: int | None = Field(default=None, ge=0)

    @field_validator("expires", mode="before")
    @classmethod
    def _timestamp(cls, value):
        return _as_float(value)

    @field_validator("options", mode="before")
    @classmethod
    def _options_tuple(cls, value):
        return _as_tuple(value)

    @field_validator("frame", mode="before")
    @classmethod
    def _empty_frame(cls, value):
        if value is None or value == {}:
            return None
        return value

    @model_validator(mode="after")
    def _ordered_unique_options(self):
        for item in self.options:
            if type(item) is not str or not re.fullmatch(DISH_CODE_RE, item):
                raise ValueError("Result options must be exact dish codes.")
        if len(self.options) != len(set(self.options)):
            raise ValueError("Result options must be unique.")
        return self


class ReadFocus(StrictModel):
    kind: Literal["read"] = "read"
    result_set_id: str = Field(min_length=1, max_length=128)
    scope_key: str = Field(min_length=1, max_length=128)
    generation: int = Field(ge=0)
    cart_revision: int = Field(ge=0)
    issued_revision: int = Field(ge=0)
    expires_at: float
    personalization_epoch: int | None = Field(default=None, ge=0)

    @field_validator("expires_at", mode="before")
    @classmethod
    def _timestamp(cls, value):
        return _as_float(value)


class CartLineFocus(StrictModel):
    kind: Literal["cart_line"] = "cart_line"
    line_id: str = Field(min_length=1, max_length=128)
    dish_id: str = Field(pattern=DISH_CODE_RE)
    scope_key: str = Field(min_length=1, max_length=128)
    generation: int = Field(ge=0)
    cart_revision: int = Field(ge=0)
    quantity: int = Field(ge=1, le=100)
    expires_at: float
    personalization_epoch: int | None = Field(default=None, ge=0)

    @field_validator("expires_at", mode="before")
    @classmethod
    def _timestamp(cls, value):
        return _as_float(value)


class LastBudgetEffect(StrictModel):
    kind: Literal["budget_effect"] = "budget_effect"
    scope: Literal["order_hard_cap", "saved_profile", "group_limit"]
    amount: int = Field(ge=0, le=MAX_MONEY)
    scope_key: str = Field(min_length=1, max_length=128)
    generation: int = Field(ge=0)
    cart_revision: int = Field(ge=0)
    committed: Literal[True] = True
    expires_at: float
    personalization_epoch: int | None = Field(default=None, ge=0)

    @field_validator("expires_at", mode="before")
    @classmethod
    def _timestamp(cls, value):
        return _as_float(value)


FocusState = Annotated[
    ReadFocus | CartLineFocus | LastBudgetEffect,
    Field(discriminator="kind"),
]
_focus_adapter = TypeAdapter(FocusState)


# ---------------------------------------------------------------------------
# Pure mirrors of existing v2 pending shapes (preserved, never converted)


_ALLERGENS = {"peanut", "tree_nut", "gluten", "dairy", "egg", "shellfish", "soy"}
_ALLERGEN_ALIASES = {
    "peanuts": "peanut",
    "groundnut": "peanut",
    "groundnuts": "peanut",
    "eggs": "egg",
    "tree_nuts": "tree_nut",
    "milk": "dairy",
    "soya": "soy",
    "wheat": "gluten",
    "nuts": "nuts",
    "nut": "nuts",
}


def _normalize_allergens(values):
    result = set()
    for name in values:
        if type(name) is not str:
            raise ValueError("Allergen names must be text.")
        key = name.strip().lower().replace("-", "_").replace(" ", "_")
        key = _ALLERGEN_ALIASES.get(key, key)
        if key == "nuts":
            result.update({"tree_nut", "peanut"})
        elif key in _ALLERGENS:
            result.add(key)
        else:
            raise ValueError("Unrecognised allergen.")
    return tuple(sorted(result))


class RestrictionsState(StrictModel):
    diet: Literal["veg", "nonveg", "eggetarian", "jain"] | None = None
    allergens: tuple[str, ...] = ()
    max_total: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    max_eta: int | None = Field(default=None, ge=0, le=1440)

    @field_validator("allergens", mode="before")
    @classmethod
    def _allergens(cls, value):
        if value is None:
            return ()
        return _normalize_allergens(_as_tuple(value))


class LegacyIntentMoney(StrictModel):
    minimum: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    maximum: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    scope: Literal["total", "unit", "remaining"] = "total"


class LegacyIntentState(StrictModel):
    query: str = Field(default="", max_length=90)
    restaurant: str = Field(default="", max_length=80)
    cuisine: str = Field(default="", max_length=40)
    diet: Literal["veg", "nonveg", "eggetarian", "jain"] | None = None
    allergens: tuple[str, ...] = ()
    spend: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    money: LegacyIntentMoney | None = None
    minutes: int | None = Field(default=None, ge=1)
    quantity: int = Field(default=1, ge=1, le=100)
    spice: Literal["mild", "spicy", "any"] = "any"
    mode: Literal["search", "order", "clarify", "swap", "quantity", "remove"] = "search"
    language: Literal["en", "hi"] = "en"
    clarify_message: str = Field(default="", max_length=200)

    @field_validator("allergens", mode="before")
    @classmethod
    def _allergens(cls, value):
        if value is None:
            return ()
        return _as_tuple(value)


class CartEditState(StrictModel):
    operation: Literal["add", "set", "swap", "remove"] = "add"
    dish_id: str | None = Field(default=None, max_length=32)
    line_id: str | None = Field(default=None, max_length=128)
    quantity: int = Field(default=1, ge=1, le=100)
    expected_revision: int | None = Field(default=None, ge=0)
    cart_id: str | None = Field(default=None, max_length=128)
    shared: bool = False
    constraints: RestrictionsState | None = None
    budget_approval: str = Field(min_length=1, max_length=200)


class LineOptionState(StrictModel):
    line_id: str = Field(min_length=1, max_length=128)
    dish_id: str = Field(min_length=1, max_length=32)
    name: str = Field(min_length=1, max_length=90)


class PendingV2Base(StrictModel):
    version: Literal[2] = 2
    actor: str = Field(min_length=1, max_length=128)
    cart: str = Field(min_length=1, max_length=128)
    revision: int = Field(ge=0)
    expires_at: float

    @field_validator("version", mode="before")
    @classmethod
    def _exact_version(cls, value):
        if type(value) is not int or value != 2:
            raise ValueError("Pending v2 version must be the exact integer 2.")
        return value

    @field_validator("expires_at", mode="before")
    @classmethod
    def _timestamp(cls, value):
        return _as_float(value)


class BudgetQuestionV2(PendingV2Base):
    kind: Literal["budget_challenge"] = "budget_challenge"
    args: CartEditState
    total: int = Field(ge=0, le=MAX_MONEY)
    limit: int = Field(ge=0, le=MAX_MONEY)


class CheckoutFirstV2(PendingV2Base):
    kind: Literal["checkout_first"] = "checkout_first"
    confirmation_id: str = Field(min_length=1, max_length=200)
    total: int = Field(ge=0, le=MAX_MONEY)


class CheckoutSecondV2(PendingV2Base):
    kind: Literal["checkout_second"] = "checkout_second"
    confirmation_id: str = Field(min_length=1, max_length=200)
    second_confirmation_id: str = Field(min_length=1, max_length=200)
    total: int = Field(ge=0, le=MAX_MONEY)


class ReadOfferV2(PendingV2Base):
    kind: Literal["read_offer"] = "read_offer"
    purpose: Literal["browse", "additional"]
    limit: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    available: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    browse_spend: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    quantity: int = Field(default=1, ge=1, le=100)
    allow_other_dish: bool = False
    query: str = Field(default="", max_length=90)
    cuisine: str = Field(default="", max_length=40)
    restaurant: str = Field(default="", max_length=80)
    min_spice: int | None = Field(default=None, ge=0, le=5)
    max_spice: int | None = Field(default=None, ge=0, le=5)
    browse_task: BrowseState | None = None

    @model_validator(mode="after")
    def _additional_offer_bounds(self):
        if self.purpose == "additional" and (
            self.limit is None
            or self.available is None
            or self.available > self.limit
            or self.quantity != 1
        ):
            raise ValueError("Additional read offer requires valid bounded capacity.")
        return self


class QuantityQuestionV2(PendingV2Base):
    kind: Literal["quantity_line"] = "quantity_line"
    lines: tuple[LineOptionState, ...] = Field(min_length=2, max_length=100)
    operation: Literal["set_total", "multiply", "increment"]
    quantity: int = Field(ge=1, le=100)

    @field_validator("lines", mode="before")
    @classmethod
    def _lines_tuple(cls, value):
        return _as_tuple(value)


class SwapQuestionV2(PendingV2Base):
    kind: Literal["swap_line"] = "swap_line"
    lines: tuple[LineOptionState, ...] = Field(min_length=2, max_length=100)
    text: str = Field(max_length=800)
    intent: LegacyIntentState

    @field_validator("lines", mode="before")
    @classmethod
    def _lines_tuple(cls, value):
        return _as_tuple(value)


PendingV2 = Annotated[
    BudgetQuestionV2
    | CheckoutFirstV2
    | CheckoutSecondV2
    | ReadOfferV2
    | QuantityQuestionV2
    | SwapQuestionV2,
    Field(discriminator="kind"),
]
_pending_v2_adapter = TypeAdapter(PendingV2)


# ---------------------------------------------------------------------------
# New nonfinancial v3 clarification (proposed state only; never approval token)


V3PendingKind = tt.PendingKind
RequestedField = Literal[
    "card",
    "line",
    "quantity",
    "quantity_operation",
    "budget_scope",
    "budget_amount",
    "confirmation",
]
OriginalIntent = Literal[
    "add",
    "set_total",
    "increment",
    "decrement",
    "multiply",
    "remove",
    "swap",
    "clear_own",
    "budget_change",
    "quantity_change",
]


class PartialFields(StrictModel):
    quantity: int | None = Field(default=None, ge=1, le=100)
    quantity_operation: (
        Literal["add", "set_total", "increment", "decrement", "multiply", "remove"] | None
    ) = None
    budget_scope: (
        Literal["order_hard_cap", "saved_profile", "group_limit", "browse_filter"] | None
    ) = None
    budget_change: Literal["set", "raise_by", "lower_by"] | None = None
    budget_amount: int | None = Field(default=None, ge=0, le=MAX_MONEY)


class FieldProvenance(StrictModel):
    field: str = Field(min_length=1, max_length=40, pattern=r"^[a-z][a-z0-9_]*$")
    value: str = Field(min_length=1, max_length=60)
    role: tt.EvidenceRole
    request_digest: str = Field(min_length=1, max_length=128)
    action_evidence_valid: Literal[True] = True

    @field_validator("value")
    @classmethod
    def _safe_value(cls, value):
        return _safe_text(value)


class CardCandidate(StrictModel):
    kind: Literal["card"] = "card"
    alias: str = Field(pattern=OPTION_ALIAS_RE)
    private_id: str = Field(pattern=DISH_CODE_RE)
    label: str = Field(min_length=1, max_length=90)
    restaurant: str = Field(min_length=1, max_length=80)
    variant: str | None = Field(default=None, min_length=1, max_length=80)
    unit_price: int = Field(ge=0, le=MAX_MONEY)
    eta_minutes: int = Field(ge=1, le=1440)
    quantity: int = Field(ge=1, le=100)
    currency: Literal["INR"] = "INR"

    @field_validator("label", "restaurant", "variant")
    @classmethod
    def _safe_candidate_text(cls, value):
        return None if value is None else _safe_text(value)


class LineCandidate(StrictModel):
    kind: Literal["line"] = "line"
    alias: str = Field(pattern=LINE_ALIAS_RE)
    private_id: str = Field(min_length=1, max_length=128)
    dish_id: str = Field(pattern=DISH_CODE_RE)
    label: str = Field(min_length=1, max_length=90)
    variant: str | None = Field(default=None, min_length=1, max_length=80)
    quantity: int = Field(ge=1, le=100)
    line_total: int = Field(ge=0, le=MAX_MONEY)
    currency: Literal["INR"] = "INR"

    @field_validator("label", "variant")
    @classmethod
    def _safe_candidate_text(cls, value):
        return None if value is None else _safe_text(value)


CandidateProof = Annotated[
    CardCandidate | LineCandidate,
    Field(discriminator="kind"),
]


_KIND_FIELDS = {
    "which_card": "card",
    "which_owned_line": "line",
    "which_quantity": "quantity",
    "which_quantity_operation": "quantity_operation",
    "which_budget_scope": "budget_scope",
    "which_budget_amount": "budget_amount",
    "confirm_clear_own": "confirmation",
}


class ClarificationQuestionV3(StrictModel):
    version: Literal[3] = 3
    kind: V3PendingKind
    question_id: str = Field(pattern=QUESTION_ID_RE)
    actor: str = Field(min_length=1, max_length=128)
    cart: str = Field(min_length=1, max_length=128)
    view_scope_hash: str = Field(min_length=1, max_length=128)
    generation: int = Field(ge=0)
    issue_turn_revision: int = Field(ge=0)
    expected_cart_revision: int = Field(ge=0)
    created_at: float
    expires_at: float
    history_epoch: int | None = Field(default=None, ge=0)
    attempts: int = Field(default=0, ge=0, le=MAX_ATTEMPTS)
    original_intent: OriginalIntent
    fields: PartialFields = Field(default_factory=PartialFields)
    field_evidence: tuple[FieldProvenance, ...] = Field(min_length=1, max_length=12)
    request_digest: str = Field(min_length=1, max_length=128)
    requested_field: RequestedField
    candidates: tuple[CandidateProof, ...] = Field(default=(), max_length=20)
    origin_result: ResultSetState | None = None
    origin_line: OwnLineSnapshot | None = None
    source_frame: BrowseState | None = None

    @field_validator("version", mode="before")
    @classmethod
    def _exact_version(cls, value):
        if type(value) is not int or value != 3:
            raise ValueError("Clarification v3 version must be the exact integer 3.")
        return value

    @field_validator("created_at", "expires_at", mode="before")
    @classmethod
    def _timestamps(cls, value):
        return _as_float(value)

    @field_validator("field_evidence", mode="before")
    @classmethod
    def _evidence_tuple(cls, value):
        return _as_tuple(value)

    @field_validator("candidates", mode="before")
    @classmethod
    def _candidates_tuple(cls, value):
        return _as_tuple(value)

    @model_validator(mode="after")
    def _typed_question_invariants(self):
        if self.requested_field != _KIND_FIELDS[self.kind]:
            raise ValueError("Requested field must match the clarification kind.")
        if not (self.expires_at > self.created_at):
            raise ValueError("Question expiry must follow creation.")
        if self.expires_at > self.created_at + PENDING_TTL_SECONDS:
            raise ValueError("Question expiry exceeds the bounded TTL.")
        fields = self.fields
        for entry in self.field_evidence:
            if entry.request_digest != self.request_digest:
                raise ValueError("Field provenance must belong to this request.")
        aliases = [item.alias for item in self.candidates]
        if len(aliases) != len(set(aliases)):
            raise ValueError("Candidate aliases must be unique.")
        private_ids = [item.private_id for item in self.candidates]
        if len(private_ids) != len(set(private_ids)):
            raise ValueError("Candidate proofs must be unique.")
        if self.kind == "which_card":
            if self.origin_result is None:
                raise ValueError("Card clarification requires origin result proof.")
            if self.expires_at > self.origin_result.expires:
                raise ValueError("Question cannot outlive the origin result snapshot.")
            if fields.budget_scope is not None or fields.budget_change is not None or fields.budget_amount is not None:
                raise ValueError("Card clarification cannot carry budget fields.")
            if self.original_intent not in {
                "add", "set_total", "increment", "decrement", "multiply", "remove",
            }:
                raise ValueError("Card clarification requires a positive cart operation.")
            if not 2 <= len(self.candidates) <= 3:
                raise ValueError("Card clarification requires 2-3 bounded candidates.")
            if len(self.candidates) != len(self.origin_result.options):
                raise ValueError("Card candidates must match the origin result.")
            for index, candidate in enumerate(self.candidates, start=1):
                if not isinstance(candidate, CardCandidate):
                    raise TypeError("Card clarification requires card candidates.")
                if candidate.alias != f"O{index}":
                    raise ValueError("Card candidate aliases must follow origin order.")
                if candidate.private_id != self.origin_result.options[index - 1]:
                    raise ValueError("Card candidate proof must match origin result.")
        elif self.kind == "which_owned_line":
            if self.origin_result is not None:
                raise ValueError("Line clarification cannot carry a card result proof.")
            if fields.budget_scope is not None or fields.budget_change is not None or fields.budget_amount is not None:
                raise ValueError("Line clarification cannot carry budget fields.")
            if self.original_intent not in {
                "add", "set_total", "increment", "decrement", "multiply", "remove", "swap",
            }:
                raise ValueError("Line clarification requires a positive line operation.")
            if not 2 <= len(self.candidates) <= 20:
                raise ValueError("Line clarification requires bounded own-line candidates.")
            for index, candidate in enumerate(self.candidates, start=1):
                if not isinstance(candidate, LineCandidate):
                    raise TypeError("Line clarification requires line candidates.")
                if candidate.alias != f"L{index}":
                    raise ValueError("Line candidate aliases must follow current order.")
        elif self.kind == "which_quantity":
            if fields.quantity is not None:
                raise ValueError("Quantity question cannot carry a filled quantity.")
            if self.original_intent not in {"set_total", "increment", "decrement", "multiply"}:
                raise ValueError("Quantity question requires a quantity operation.")
            if fields.budget_scope is not None or fields.budget_change is not None or fields.budget_amount is not None:
                raise ValueError("Quantity question cannot carry budget fields.")
        elif self.kind == "which_quantity_operation":
            if fields.quantity_operation is not None:
                raise ValueError("Operation question cannot carry a filled operation.")
            if self.original_intent not in {
                "quantity_change", "set_total", "increment", "decrement", "multiply",
            }:
                raise ValueError("Operation question requires a quantity operation family.")
            if fields.budget_scope is not None or fields.budget_change is not None or fields.budget_amount is not None:
                raise ValueError("Operation question cannot carry budget fields.")
        elif self.kind == "which_budget_scope":
            if fields.budget_scope is not None:
                raise ValueError("Scope question cannot carry a filled scope.")
            if self.original_intent != "budget_change":
                raise ValueError("Scope question requires a budget intent.")
            if self.candidates or self.origin_result is not None or self.origin_line is not None:
                raise ValueError("Scope question cannot carry cart/card proof.")
            if fields.quantity is not None or fields.quantity_operation is not None:
                raise ValueError("Scope question cannot carry quantity fields.")
        elif self.kind == "which_budget_amount":
            if fields.budget_amount is not None:
                raise ValueError("Amount question cannot carry a filled amount.")
            if fields.budget_scope is None:
                raise ValueError("Amount question requires the validated scope.")
            if self.original_intent != "budget_change":
                raise ValueError("Amount question requires a budget intent.")
            if self.candidates or self.origin_result is not None or self.origin_line is not None:
                raise ValueError("Amount question cannot carry cart/card proof.")
            if fields.quantity is not None or fields.quantity_operation is not None:
                raise ValueError("Amount question cannot carry quantity fields.")
        elif self.kind == "confirm_clear_own":
            if self.original_intent != "clear_own":
                raise ValueError("Clear confirmation requires clear-own intent.")
            if self.candidates and not all(isinstance(c, LineCandidate) for c in self.candidates):
                raise ValueError("Clear confirmation candidates must be own lines.")
            if fields != PartialFields():
                raise ValueError("Clear confirmation cannot carry partial action fields.")
            if self.origin_result is not None or self.origin_line is not None:
                raise ValueError("Clear confirmation cannot carry card proof.")
        return self


PendingQuestionState = Annotated[
    BudgetQuestionV2
    | CheckoutFirstV2
    | CheckoutSecondV2
    | ReadOfferV2
    | QuantityQuestionV2
    | SwapQuestionV2
    | ClarificationQuestionV3,
    Field(discriminator="kind"),
]
_pending_adapter = TypeAdapter(PendingQuestionState)


# ---------------------------------------------------------------------------
# Admitted snapshot and immutable context


class AdmittedSnapshot(StrictModel):
    actor: str = Field(min_length=1, max_length=128)
    cart: str = Field(min_length=1, max_length=128)
    scope_key: str = Field(min_length=1, max_length=128)
    generation: int = Field(ge=0)
    chat_revision: int = Field(ge=0)
    cart_revision: int = Field(ge=0)
    now: float
    memory_enabled: bool = True
    memory_epoch: int = Field(default=0, ge=0)
    request_digest: str = Field(default="", max_length=128)
    state: dict[str, Any] = Field(default_factory=dict)
    visible_cards: tuple[CardSnapshot, ...] = Field(default=(), max_length=3)
    own_lines: tuple[OwnLineSnapshot, ...] = Field(default=(), max_length=20)

    @field_validator("now", mode="before")
    @classmethod
    def _now(cls, value):
        return _as_float(value)

    @field_validator("visible_cards", mode="before")
    @classmethod
    def _cards_tuple(cls, value):
        if value is None:
            return ()
        return _as_tuple(value)

    @field_validator("own_lines", mode="before")
    @classmethod
    def _lines_tuple(cls, value):
        if value is None:
            return ()
        return _as_tuple(value)

    @model_validator(mode="after")
    def _unique_visible_identities(self):
        card_ids = [item.dish_id for item in self.visible_cards]
        if len(card_ids) != len(set(card_ids)):
            raise ValueError("Visible card dish IDs must be unique.")
        line_ids = [item.line_id for item in self.own_lines]
        if len(line_ids) != len(set(line_ids)):
            raise ValueError("Own line IDs must be unique.")
        return self


ContextIssue = Literal[
    "invalid",
    "expired",
    "stale_scope",
    "stale_generation",
    "stale_cart_revision",
    "stale_epoch",
    "disabled_memory",
]


class ImmutableTurnContext(StrictModel):
    actor: str = Field(min_length=1, max_length=128)
    cart: str = Field(min_length=1, max_length=128)
    scope_key: str = Field(min_length=1, max_length=128)
    generation: int = Field(ge=0)
    chat_revision: int = Field(ge=0)
    cart_revision: int = Field(ge=0)
    now: float
    request_digest: str = Field(min_length=1, max_length=128)
    memory_enabled: bool
    memory_epoch: int = Field(ge=0)
    browse_context: BrowseState | None = None
    browse_issue: ContextIssue | None = None
    browse_personalization_epoch: int | None = Field(default=None, ge=0)
    result_set: ResultSetState | None = None
    result_issue: ContextIssue | None = None
    visible_options: tuple[ProjectedOption, ...] = Field(default=(), max_length=3)
    visible_own_lines: tuple[ProjectedOwnLine, ...] = Field(default=(), max_length=20)
    pending: PendingQuestionState | None = None
    pending_issue: ContextIssue | None = None
    pending_personalization_epoch: int | None = Field(default=None, ge=0)
    focus: FocusState | None = None
    focus_issue: ContextIssue | None = None
    retired_dish_ids: tuple[str, ...] = Field(default=(), max_length=MAX_RETIRED_DISH_IDS)
    reply_personalization_epoch: int | None = Field(default=None, ge=0)
    require_explicit_dish: bool = False

    def minimal_context(self) -> tt.MinimalTurnContext:
        browse = self.browse_context.to_minimal() if self.browse_context else None
        language_hint = "und"
        if self.browse_context is not None:
            language_hint = "hi" if self.browse_context.language == "hi" else "en"
        options = [
            tt.VisibleOption(
                alias=item.alias,
                label=item.label,
                restaurant=item.restaurant,
                unit_price=item.unit_price,
                eta_minutes=item.eta_minutes,
                quantity=item.quantity,
                currency="INR",
            )
            for item in self.visible_options
        ]
        lines = [
            tt.VisibleOwnLine(
                alias=item.alias,
                label=item.label,
                quantity=item.quantity,
                line_total=item.line_total,
                currency="INR",
            )
            for item in self.visible_own_lines
        ]
        pending = None
        if isinstance(self.pending, ClarificationQuestionV3):
            pending = tt.PendingHint(
                kind=self.pending.kind,
                missing_field=self.pending.requested_field,
            )
        return tt.MinimalTurnContext(
            language_hint=language_hint,
            browse=browse,
            visible_options=options,
            visible_own_lines=lines,
            pending=pending,
        )


def _load_browse(raw) -> BrowseState | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise TypeError("Browse context must be an object.")
    return BrowseState.model_validate(copy.deepcopy(raw))


def _load_result(raw) -> ResultSetState | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise TypeError("Result set must be an object.")
    data = copy.deepcopy(raw)
    frame = data.get("frame")
    if isinstance(frame, dict) and frame:
        # Validate/normalize the immutable frame through the same strict model.
        data["frame"] = _load_browse(frame)
    elif frame == {} or frame is None:
        data["frame"] = None
    else:
        raise TypeError("Result frame must be an object or empty.")
    return ResultSetState.model_validate(data)


def _load_focus(raw) -> FocusState | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise TypeError("Focus must be an object.")
    return _focus_adapter.validate_python(copy.deepcopy(raw))


def _project_epoch(raw, *, memory_enabled, memory_epoch):
    if raw is None:
        return None, None
    if type(raw) is not int or raw < 0:
        return None, "stale_epoch"
    if not memory_enabled:
        return None, "disabled_memory"
    if raw != memory_epoch:
        return None, "stale_epoch"
    return raw, None


def build_turn_context(admitted_snapshot) -> ImmutableTurnContext:
    """Project a deep-copied admitted snapshot into an immutable pure context."""
    if isinstance(admitted_snapshot, AdmittedSnapshot):
        raw_input = admitted_snapshot.model_dump()
    elif isinstance(admitted_snapshot, dict):
        raw_input = copy.deepcopy(admitted_snapshot)
    else:
        raise TypeError("An admitted snapshot mapping is required.")
    raw = AdmittedSnapshot.model_validate(raw_input)
    state = copy.deepcopy(raw.state)
    if not isinstance(state, dict):
        state = {}

    request_digest = raw.request_digest or _digest_json([
        raw.scope_key, raw.generation, raw.chat_revision, raw.cart_revision,
    ])

    # Browse task + personalization epoch.
    browse = None
    browse_issue = None
    browse_epoch = None
    raw_browse = state.get("browse_context")
    if raw_browse is not None:
        try:
            browse = _load_browse(raw_browse)
        except (ValidationError, ValueError, TypeError):
            browse_issue = "invalid"
        if browse is not None:
            epoch, issue = _project_epoch(
                state.get("browse_personalization_epoch"),
                memory_enabled=raw.memory_enabled,
                memory_epoch=raw.memory_epoch,
            )
            if issue is not None:
                browse = None
                browse_issue = issue
            else:
                browse_epoch = epoch

    # Result set + visible cards.
    result = None
    result_issue = None
    raw_result = state.get("result_set")
    if raw_result is not None:
        try:
            candidate = _load_result(raw_result)
        except (ValidationError, ValueError, TypeError):
            candidate = None
            result_issue = "invalid"
        if candidate is not None:
            if candidate.expires <= raw.now:
                result_issue = "expired"
            elif candidate.expires > raw.now + RESULT_TTL_SECONDS:
                result_issue = "invalid"
            elif candidate.generation != raw.generation:
                result_issue = "stale_generation"
            elif candidate.cart_revision != raw.cart_revision:
                result_issue = "stale_cart_revision"
            else:
                epoch, issue = _project_epoch(
                    candidate.personalization_epoch,
                    memory_enabled=raw.memory_enabled,
                    memory_epoch=raw.memory_epoch,
                )
                if issue is not None:
                    result_issue = issue
                else:
                    result = candidate

    visible_options = ()
    if result is not None:
        cards_by_id = {item.dish_id: item for item in raw.visible_cards}
        projected = []
        for index, dish_id in enumerate(result.options, start=1):
            item = cards_by_id.get(dish_id)
            if item is None:
                continue
            projected.append(
                ProjectedOption(
                    alias=f"O{index}",
                    dish_id=dish_id,
                    label=item.label,
                    restaurant=item.restaurant,
                    unit_price=item.unit_price,
                    eta_minutes=item.eta_minutes,
                    quantity=item.quantity,
                    variant=item.variant,
                )
            )
        visible_options = tuple(projected)

    visible_own_lines = tuple(
        ProjectedOwnLine(
            alias=f"L{index}",
            line_id=item.line_id,
            dish_id=item.dish_id,
            label=item.label,
            quantity=item.quantity,
            line_total=item.line_total,
            variant=item.variant,
        )
        for index, item in enumerate(raw.own_lines, start=1)
    )

    # Pending question (existing v2 exact or inert v3 clarification).
    pending = None
    pending_issue = None
    pending_epoch = None
    raw_pending = state.get("pending")
    if raw_pending is not None:
        if not isinstance(raw_pending, dict):
            pending_issue = "invalid"
        else:
            version = raw_pending.get("version")
            if type(version) is not int or version not in (2, 3):
                pending_issue = "invalid"
            elif version == 2:
                try:
                    question = _pending_v2_adapter.validate_python(copy.deepcopy(raw_pending))
                except (ValidationError, ValueError, TypeError):
                    question = None
                    pending_issue = "invalid"
                if question is not None:
                    if (question.actor, question.cart) != (raw.actor, raw.cart):
                        pending_issue = "stale_scope"
                    elif isinstance(question, BudgetQuestionV2) and (
                        (question.args.cart_id or raw.actor) != raw.cart
                        or question.args.expected_revision != question.revision
                    ):
                        pending_issue = "invalid"
                    elif question.expires_at <= raw.now:
                        pending_issue = "expired"
                    elif question.revision != raw.cart_revision:
                        pending_issue = "stale_cart_revision"
                    else:
                        epoch, issue = _project_epoch(
                            state.get("pending_personalization_epoch"),
                            memory_enabled=raw.memory_enabled,
                            memory_epoch=raw.memory_epoch,
                        )
                        if issue is not None:
                            pending_issue = issue
                        else:
                            pending_epoch = epoch
                            pending = question
            else:
                try:
                    question = ClarificationQuestionV3.model_validate(
                        copy.deepcopy(raw_pending)
                    )
                except (ValidationError, ValueError, TypeError):
                    question = None
                    pending_issue = "invalid"
                if question is not None:
                    if (
                        question.actor != raw.actor
                        or question.cart != raw.cart
                        or question.view_scope_hash != raw.scope_key
                    ):
                        pending_issue = "stale_scope"
                    elif question.generation != raw.generation:
                        pending_issue = "stale_generation"
                    elif question.expected_cart_revision != raw.cart_revision:
                        pending_issue = "stale_cart_revision"
                    elif question.expires_at <= raw.now:
                        pending_issue = "expired"
                    elif question.issue_turn_revision > raw.chat_revision or (
                        question.origin_result is not None
                        and (
                            question.origin_result.generation != raw.generation
                            or question.origin_result.cart_revision != raw.cart_revision
                        )
                    ):
                        pending_issue = "invalid"
                    elif not raw.memory_enabled and (
                        question.history_epoch is not None
                        or state.get("pending_personalization_epoch") is not None
                    ):
                        pending_issue = "disabled_memory"
                    elif question.history_epoch is not None and question.history_epoch != raw.memory_epoch:
                        pending_issue = "stale_epoch"
                    elif (
                        question.origin_result is not None
                        and question.origin_result.personalization_epoch is not None
                    ):
                        epoch, issue = _project_epoch(
                            question.origin_result.personalization_epoch,
                            memory_enabled=raw.memory_enabled,
                            memory_epoch=raw.memory_epoch,
                        )
                        if issue is not None:
                            pending_issue = issue
                    if pending_issue is None:
                        epoch, issue = _project_epoch(
                            state.get("pending_personalization_epoch"),
                            memory_enabled=raw.memory_enabled,
                            memory_epoch=raw.memory_epoch,
                        )
                        if issue is not None:
                            pending_issue = issue
                        else:
                            pending_epoch = epoch
                            if question.kind in ("which_owned_line", "confirm_clear_own"):
                                if len(question.candidates) != len(raw.own_lines):
                                    pending_issue = "invalid"
                                else:
                                    for index, candidate in enumerate(question.candidates):
                                        line = raw.own_lines[index]
                                        if (
                                            candidate.alias != f"L{index + 1}"
                                            or line.line_id != candidate.private_id
                                            or line.dish_id != candidate.dish_id
                                            or line.quantity != candidate.quantity
                                            or line.line_total != candidate.line_total
                                            or line.variant != candidate.variant
                                        ):
                                            pending_issue = "invalid"
                                            break
                            if pending_issue is None:
                                pending = question

    # Typed focus pointer.
    focus = None
    focus_issue = None
    raw_focus = state.get("focus")
    if raw_focus is not None:
        try:
            candidate_focus = _load_focus(raw_focus)
        except (ValidationError, ValueError, TypeError):
            candidate_focus = None
            focus_issue = "invalid"
        if candidate_focus is not None:
            if candidate_focus.expires_at <= raw.now:
                focus_issue = "expired"
            elif candidate_focus.expires_at > raw.now + PENDING_TTL_SECONDS:
                focus_issue = "invalid"
            elif candidate_focus.scope_key != raw.scope_key:
                focus_issue = "stale_scope"
            elif candidate_focus.generation != raw.generation:
                focus_issue = "stale_generation"
            elif candidate_focus.cart_revision != raw.cart_revision:
                focus_issue = "stale_cart_revision"
            else:
                _, issue = _project_epoch(
                    candidate_focus.personalization_epoch,
                    memory_enabled=raw.memory_enabled,
                    memory_epoch=raw.memory_epoch,
                )
                if issue is not None:
                    focus_issue = issue
                elif (
                    isinstance(candidate_focus, ReadFocus)
                    and (result is None or result.id != candidate_focus.result_set_id)
                ) or (
                    isinstance(candidate_focus, CartLineFocus)
                    and not any(
                        line.line_id == candidate_focus.line_id
                        and line.dish_id == candidate_focus.dish_id
                        for line in raw.own_lines
                    )
                ):
                    focus_issue = "stale_scope"
                else:
                    focus = candidate_focus

    # Bounded retired tombstones (valid dish codes only, deterministic order).
    retired = []
    raw_retired = state.get("retired_dish_ids")
    if isinstance(raw_retired, list):
        for item in raw_retired:
            if (
                type(item) is str
                and re.fullmatch(DISH_CODE_RE, item)
                and item not in retired
            ):
                retired.append(item)
    retired = tuple(retired[-MAX_RETIRED_DISH_IDS:])

    reply_epoch, _ = _project_epoch(
        state.get("reply_personalization_epoch"),
        memory_enabled=raw.memory_enabled,
        memory_epoch=raw.memory_epoch,
    )

    return ImmutableTurnContext(
        actor=raw.actor,
        cart=raw.cart,
        scope_key=raw.scope_key,
        generation=raw.generation,
        chat_revision=raw.chat_revision,
        cart_revision=raw.cart_revision,
        now=raw.now,
        request_digest=request_digest,
        memory_enabled=raw.memory_enabled,
        memory_epoch=raw.memory_epoch,
        browse_context=browse,
        browse_issue=browse_issue,
        browse_personalization_epoch=browse_epoch,
        result_set=result,
        result_issue=result_issue,
        visible_options=visible_options,
        visible_own_lines=visible_own_lines,
        pending=pending,
        pending_issue=pending_issue,
        pending_personalization_epoch=pending_epoch,
        focus=focus,
        focus_issue=focus_issue,
        retired_dish_ids=retired,
        reply_personalization_epoch=reply_epoch,
        require_explicit_dish=state.get("require_explicit_dish") is True,
    )
