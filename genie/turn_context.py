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
import math
import re
import unicodedata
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
MAX_INTERNAL_CHARS = 16_384
MAX_INTERNAL_DEPTH = 16
MAX_INTERNAL_VISITS = 8_192
MAX_INT_DIGITS = 18


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False,
        revalidate_instances="always",
    )


def _safe_text(value: str) -> str:
    if not value.strip():
        raise ValueError("Text must not be blank.")
    for ch in value:
        if ch == "\x00" or unicodedata.category(ch) in {"Cc", "Cs"}:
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


def question_id_for(
    *, actor, cart, scope_key, generation, issue_turn_revision,
    cart_revision, request_digest, kind, requested_field, original_intent,
    fields,
) -> str:
    fields_dump = (
        fields.model_dump(mode="json")
        if hasattr(fields, "model_dump")
        else dict(fields)
    )
    payload = {
        "actor": actor,
        "cart": cart,
        "scope": scope_key,
        "generation": generation,
        "issue_revision": issue_turn_revision,
        "cart_revision": cart_revision,
        "request": request_digest,
        "kind": kind,
        "requested_field": requested_field,
        "original_intent": original_intent,
        "fields": fields_dump,
    }
    return "q3_" + _digest_json(payload)[:24]


def bounded_plain(value, *, strict_unicode=True):
    """Convert a typed/container value with bounded depth, size and cycle checks."""
    active = set()
    budget = [MAX_INTERNAL_CHARS]
    visits = [MAX_INTERNAL_VISITS]

    def charge(amount):
        budget[0] -= amount
        if budget[0] < 0:
            raise ValueError("Internal value exceeds the bounded size.")

    def text(value):
        if len(value) > MAX_INTERNAL_CHARS:
            raise ValueError("Internal text exceeds the bounded size.")
        if strict_unicode:
            try:
                value.encode("utf8")
            except UnicodeEncodeError:
                raise ValueError("Internal text is not valid Unicode.") from None
        charge(len(value) + 2)
        return value

    def walk(node, depth):
        visits[0] -= 1
        if visits[0] < 0:
            raise ValueError("Internal value exceeds the traversal budget.")
        if depth > MAX_INTERNAL_DEPTH:
            raise ValueError("Internal value is nested too deeply.")
        if node is None:
            charge(4)
            return None
        if type(node) is bool:
            charge(5 if node else 4)
            return node
        if type(node) is int:
            if abs(node) >= 10 ** MAX_INT_DIGITS:
                raise ValueError("Internal integer exceeds the supported range.")
            charge(len(str(node)))
            return node
        if type(node) is float:
            if not math.isfinite(node):
                raise ValueError("Internal number must be finite.")
            charge(len(str(node)))
            return node
        if type(node) is str:
            return text(node)
        if isinstance(node, BaseModel):
            marker = id(node)
            if marker in active:
                raise ValueError("Internal value contains a cycle.")
            active.add(marker)
            try:
                fields = type(node).model_fields
                data = node.__dict__
                extra = getattr(node, "__pydantic_extra__", None)
                if (
                    type(data) is not dict
                    or len(data) > len(fields)
                    or set(data) - fields.keys()
                    or extra
                ):
                    raise ValueError("Internal model has unexpected fields.")
                return {
                    key: walk(data[key], depth + 1)
                    for key in fields
                    if key in data
                }
            finally:
                active.remove(marker)
        if type(node) in (list, tuple):
            marker = id(node)
            if marker in active:
                raise ValueError("Internal value contains a cycle.")
            active.add(marker)
            try:
                if len(node) > MAX_INTERNAL_VISITS:
                    raise ValueError("Internal collection is too large.")
                items = [walk(item, depth + 1) for item in node]
                return tuple(items) if type(node) is tuple else items
            finally:
                active.remove(marker)
        if type(node) is dict:
            marker = id(node)
            if marker in active:
                raise ValueError("Internal value contains a cycle.")
            active.add(marker)
            try:
                if len(node) > MAX_INTERNAL_VISITS:
                    raise ValueError("Internal mapping is too large.")
                result = {}
                for key, item in node.items():
                    if type(key) is not str:
                        raise ValueError("Internal mapping keys must be text.")
                    result[text(key)] = walk(item, depth + 1)
                return result
            finally:
                active.remove(marker)
        raise ValueError("Internal value contains an unsupported type.")

    return walk(value, 0)


def validate_internal(model_type, value):
    """Strictly validate an internal model after bounded defensive conversion."""
    if not isinstance(model_type, type) or not issubclass(model_type, BaseModel):
        raise TypeError("An internal model type is required.")
    if type(value) is model_type or isinstance(value, model_type) or type(value) is dict:
        data = bounded_plain(value)
    else:
        raise ValueError("An internal model or mapping is required.")
    return model_type.model_validate(data)


# ---------------------------------------------------------------------------
# Frozen internal operation-origin and selected-evidence contract


class SelectedEvidence(StrictModel):
    """One normalized evidence binding carried from the P1 proposal boundary."""

    slot: str = Field(min_length=1, max_length=40, pattern=r"^[a-z][a-z0-9_]*$")
    role: tt.EvidenceRole
    quote: str = Field(min_length=1, max_length=tt.MAX_QUOTE_CHARS)
    occurrence: int = Field(default=0, ge=0, le=1000)
    value: str | None = Field(default=None, max_length=160)

    @field_validator("quote", "value")
    @classmethod
    def _safe_evidence_text(cls, value):
        return None if value is None else _safe_text(value)


class OperationOrigin(StrictModel):
    """Trusted canonical origin for one admitted turn (never provider-visible)."""

    actor: str = Field(min_length=1, max_length=128)
    cart: str = Field(min_length=1, max_length=128)
    scope_key: str = Field(min_length=1, max_length=128)
    generation: int = Field(ge=0)
    chat_revision: int = Field(ge=0)
    cart_revision: int = Field(ge=0)
    request_key: str = Field(min_length=1, max_length=128)
    payload_fingerprint: str = Field(default="", max_length=128)
    policy_version: int | None = Field(default=None, ge=0)
    profile_version: int | None = Field(default=None, ge=0)
    membership_version: int | None = Field(default=None, ge=0)
    memory_enabled: bool = False
    memory_epoch: int | None = Field(default=None, ge=0)
    now: float
    result_id: str | None = Field(default=None, max_length=128)
    result_origin_revision: int | None = Field(default=None, ge=0)
    result_expires: float | None = None
    result_frame_digest: str | None = Field(default=None, max_length=128)
    question_id: str | None = Field(default=None, max_length=64)
    question_kind: str | None = Field(default=None, max_length=40)
    question_issue_revision: int | None = Field(default=None, ge=0)
    question_created_at: float | None = None
    question_expires_at: float | None = None
    question_request_digest: str | None = Field(default=None, max_length=128)

    @field_validator("now", "result_expires", "question_created_at", "question_expires_at", mode="before")
    @classmethod
    def _finite_times(cls, value):
        if value is None:
            return None
        return _as_float(value)

    @field_validator("actor", "cart", "scope_key", "request_key")
    @classmethod
    def _required_safe_text(cls, value):
        return _safe_text(value)

    @field_validator("payload_fingerprint")
    @classmethod
    def _optional_fingerprint(cls, value):
        if not value:
            return value
        return _safe_text(value)

    @field_validator(
        "result_id", "result_frame_digest", "question_id", "question_kind",
        "question_request_digest",
    )
    @classmethod
    def _optional_safe_text(cls, value):
        return None if value is None else _safe_text(value)


# ---------------------------------------------------------------------------
# Pure mirrors of legacy browse/result/focus shapes


class BrowseMoney(StrictModel):
    minimum: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    maximum: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    scope: Literal["total", "unit", "remaining"] = "total"
    minimum_inclusive: bool = True
    maximum_inclusive: bool = True

    @model_validator(mode="after")
    def _ordered(self):
        if self.minimum is None and self.maximum is None:
            raise ValueError("Money bounds cannot both be absent.")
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
            raise ValueError("An equal strict money bound is empty.")
        if self.maximum == 0 and not self.maximum_inclusive:
            raise ValueError("A strict zero maximum is empty.")
        if self.minimum == MAX_MONEY and not self.minimum_inclusive:
            raise ValueError("A strict maximum-domain lower bound is empty.")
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
    "dish_type",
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
    minimum_minutes: int | None = Field(default=None, ge=0, le=1440)
    maximum_minutes: int | None = Field(default=None, ge=0, le=1440)
    min_spice: int | None = Field(default=None, ge=0, le=5)
    max_spice: int | None = Field(default=None, ge=0, le=5)
    min_dish_rating: float | None = Field(default=None, ge=0, le=5)
    max_dish_rating: float | None = Field(default=None, ge=0, le=5)
    min_restaurant_rating: float | None = Field(default=None, ge=0, le=5)
    max_restaurant_rating: float | None = Field(default=None, ge=0, le=5)
    rating_pending: Literal["dish", "restaurant", "unspecified"] | None = None
    exclude_cheapest: bool = False
    ranking_mode: Literal["default", "cheapest", "highest_rating", "fastest"] | None = None
    excluded_cheapest_price: int | None = Field(default=None, ge=0, le=MAX_MONEY)
    diet: Literal["veg", "nonveg", "eggetarian", "jain"] | None = None
    dish_type: Literal["veg", "egg", "nonveg"] | None = None
    city: str | None = Field(default=None, max_length=60)
    restaurant_id: str | None = Field(default=None, max_length=12)
    excluded_restaurant: str | None = Field(default=None, max_length=80)
    excluded_dish: str | None = Field(default=None, max_length=90)
    history_mode: Literal["usual", "last", "untried", "favorite"] | None = None
    exclude_last: bool = False
    venues: tuple[str, ...] = Field(default=(), max_length=3)
    provenance: tuple[BrowseProvenance, ...] = Field(default=(), max_length=23)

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
        if data.get("maximum_minutes") is None and data.get("minutes") is not None:
            data["maximum_minutes"] = data["minutes"]
        if data.get("maximum_minutes") is not None and data.get("minutes") is None:
            data["minutes"] = data["maximum_minutes"]
        if data.get("minimum_minutes") is not None and data.get("maximum_minutes") is None:
            # A minimum-only duration is not the legacy maximum `minutes` slot.
            data["minutes"] = None
        money = data.get("money")
        if isinstance(money, dict):
            money = dict(money)
            money.setdefault("minimum_inclusive", True)
            money.setdefault("maximum_inclusive", True)
            data["money"] = money
        return data

    @field_validator("venues")
    @classmethod
    def _valid_venues(cls, value):
        for item in value:
            if type(item) is not str or len(item) > 80:
                raise ValueError("Invalid venue name.")
            _safe_text(item)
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

    @model_validator(mode="after")
    def _ordered_bounds(self):
        if (
            self.min_dish_rating is not None
            and self.max_dish_rating is not None
            and self.min_dish_rating > self.max_dish_rating
        ):
            raise ValueError("The dish rating minimum exceeds the maximum.")
        if (
            self.min_restaurant_rating is not None
            and self.max_restaurant_rating is not None
            and self.min_restaurant_rating > self.max_restaurant_rating
        ):
            raise ValueError("The restaurant rating minimum exceeds the maximum.")
        if (
            self.minimum_minutes is not None
            and self.maximum_minutes is not None
            and self.minimum_minutes > self.maximum_minutes
        ):
            raise ValueError("The duration minimum exceeds the maximum.")
        if (
            self.min_spice is not None
            and self.max_spice is not None
            and self.min_spice > self.max_spice
        ):
            raise ValueError("The spice minimum exceeds the maximum.")
        return self

    @field_serializer("provenance")
    def _serialize_provenance(self, value):
        return {entry.slot: entry.source for entry in value}

    def _source(self, *keys):
        for entry in self.provenance:
            if entry.slot in keys:
                return entry.source
        return None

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
        if self.quantity != 1 or any(entry.slot == "quantity" for entry in self.provenance):
            quantity = self.quantity
            slots.append(("quantity", self._source("quantity")))
        duration = None
        max_minutes = (
            self.maximum_minutes if self.maximum_minutes is not None else self.minutes
        )
        if self.minimum_minutes is not None or (
            max_minutes is not None and 1 <= max_minutes <= 1440
        ):
            duration = tt.DurationConstraint(
                minimum_minutes=self.minimum_minutes,
                maximum_minutes=max_minutes if max_minutes is not None and max_minutes >= 1 else None,
            )
            slots.append((
                "duration",
                self._source(
                    "minutes", "minimum_minutes", "maximum_minutes", "duration"
                ),
            ))
        dish_rating = None
        if self.min_dish_rating is not None or self.max_dish_rating is not None:
            dish_rating = tt.RatingBound(
                minimum=self.min_dish_rating,
                maximum=self.max_dish_rating,
            )
            slots.append((
                "dish_rating",
                self._source(
                    "dish_rating", "rating", "min_dish_rating", "max_dish_rating"
                ),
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
                    "restaurant_rating", "rating",
                    "min_restaurant_rating", "max_restaurant_rating",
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
        provenance = [
            tt.SlotProvenance(slot=slot, source=source)
            for slot, source in dict(slots).items()
            if source is not None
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
            legacy=None,
            provenance=provenance,
        )

    def to_legacy_dict(self) -> dict:
        """Export the exact legacy BrowseTask shape (no extended P1 fields)."""
        data = self.model_dump(mode="json")
        for field in (
            "minimum_minutes", "maximum_minutes", "max_dish_rating",
            "max_restaurant_rating", "ranking_mode",
        ):
            data.pop(field, None)
        if data.get("dish_type") is None:
            data.pop("dish_type", None)
        money = data.get("money")
        if isinstance(money, dict):
            data["money"] = {
                key: money.get(key)
                for key in ("minimum", "maximum", "scope")
            }
        data["provenance"] = {
            entry.slot: entry.source for entry in self.provenance
        }
        return data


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
    restaurant: str | None = Field(default=None, min_length=1, max_length=80)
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
    actor: str | None = Field(default=None, min_length=1, max_length=128)
    cart: str | None = Field(default=None, min_length=1, max_length=128)
    scope_key: str | None = Field(default=None, min_length=1, max_length=128)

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

    @field_serializer("browse_task")
    def _serialize_legacy_browse_task(self, value):
        if value is None:
            return None
        if isinstance(value, BrowseState):
            return value.to_legacy_dict()
        return value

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


class PendingProofTurn(StrictModel):
    request_digest: str = Field(min_length=1, max_length=128)
    text_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    origin: OperationOrigin
    fields: tuple[FieldProvenance, ...] = Field(default=(), max_length=12)

    @field_validator("fields", mode="before")
    @classmethod
    def _fields_tuple(cls, value):
        return _as_tuple(value)


_BUDGET_SCOPE = (
    r"order(?: hard)? (?:limit|cap|budget)|cart (?:limit|cap|budget)|"
    r"group (?:limit|cap|budget)|saved(?: profile)? budget|profile budget|"
    r"default budget|browse (?:budget|limit|filter)|search (?:budget|limit|filter)|budget limit|limit|cap|budget"
)
_BUDGET_NUMBER = r"(?:(?:₹|rs\.?|inr)\s*)?\d[\d,]*(?:\.0+)?(?:\s+(?:rupees?|rs\.?|inr|rupaye|rupay|rupaiye|rupaya|रुपये|रुपए|रुपया))?"
_BUDGET_COMMAND_PREFIX = (
    r"(?:(?:please|actually|now)\s+)*(?:(?:can|could|would) you\s+)?"
    r"(?:(?:please|actually|now)\s+)*"
    r"(?P<verb>set|change|update|adjust|raise|increase|lower|decrease|reduce)\s+"
)
_BUDGET_COMMAND = re.compile(
    _BUDGET_COMMAND_PREFIX +
    r"(?:(?:my|the|this)\s+)?(?P<scope>" + _BUDGET_SCOPE + r")"
    r"(?P<order>\s+for this order)?"
    r"(?:\s+(?:(?P<relation>to|by)\s+)?(?P<amount>" + _BUDGET_NUMBER + r"))?"
    r"(?: please)?[?]?"
)
# Only a complete explicit current-order instruction is authoritative.
# These aliases are separate surface grammars for the same typed scope.
_ROMAN_ORDER_BUDGET = re.compile(
    r"(?:please\s+)?(?:is|iss)\s+(?:(?:poore|pure)\s+)?(?:order|cart)\s+"
    r"(?:ka|ki)\s+(?:budget(?: limit)?|limit|cap)\s+(?:ko\s+)?"
    rf"(?P<amount>{_BUDGET_NUMBER})\s+(?:kar do|kar dena|kar dijiye|set kar do|rakh do|rakhna)(?: please)?"
)
_INDIC_ORDER_BUDGET = re.compile(
    r"(?:इस|पूरे)\s+(?:ऑर्डर|आर्डर|कार्ट)\s+(?:का|की)\s+"
    r"(?:बजट|सीमा|लिमिट)\s+(?:को\s+)?"
    rf"(?P<amount>{_BUDGET_NUMBER})\s+(?:कर दो|कर देना|कर दीजिए|रख दो|रखना)"
)
# A command-shaped request with an invalid or compound operand is still a
# budget request. Recognise it only to clarify; never partially execute it.
_BUDGET_SHAPED = re.compile(
    _BUDGET_COMMAND_PREFIX + r"(?:(?:my|the|this)\s+)?(?:" + _BUDGET_SCOPE + r")(?=\s|$)"
)
# A standalone declaration is also scope-ambiguous. Do not let a precise
# number silently turn a user's saved/desired budget into a checkout cap.
_BUDGET_STATEMENT_PREFIX = (
    r"(?:(?:please|actually|now)\s+)*(?:(?:keep\s+)?(?:(?:my|our|the)\s+)?|i have a\s+)"
    r"budget(?: limit)?"
)
_BUDGET_STATEMENT = re.compile(
    _BUDGET_STATEMENT_PREFIX
    + r"(?:\s+(?:is|of|at|to|should be))?\s+(?P<amount>" + _BUDGET_NUMBER + r")"
    r"(?P<order>\s+for this order)?(?: please)?"
)
_BUDGET_STATEMENT_SHAPE = re.compile(
    _BUDGET_STATEMENT_PREFIX
    + r"\s+(?:is|of|at|to|should|under|below|over|above|within|between|[₹$-]?\d)(?=\s|\d|$)"
)
_ROMAN_UNSCOPED_BUDGET = re.compile(
    r"(?:please\s+)?(?:mera|meri|hamara|hamari)\s+(?:budget(?: limit)?|limit)\s+"
    rf"(?P<amount>{_BUDGET_NUMBER})\s+(?:kar ?do|kar dena|kar dijiye|set kar do|rakh do|rakhna|rakho)(?: please)?"
)
_INDIC_UNSCOPED_BUDGET = re.compile(
    r"(?:मेरा|मेरी|हमारा|हमारी)\s+(?:बजट|सीमा|लिमिट)\s+"
    rf"(?P<amount>{_BUDGET_NUMBER})\s+(?:कर ?दो|कर देना|कर दीजिए|रख दो|रखना|रखो)"
)


def _budget_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().strip(" .!?।").split())


def is_budget_command(text: str) -> bool:
    normalized = _budget_text(text)
    return bool(
        _BUDGET_SHAPED.match(normalized)
        or _ROMAN_ORDER_BUDGET.fullmatch(normalized)
        or _INDIC_ORDER_BUDGET.fullmatch(normalized)
        or _BUDGET_STATEMENT_SHAPE.match(normalized)
        or _BUDGET_STATEMENT.fullmatch(normalized)
        or _ROMAN_UNSCOPED_BUDGET.fullmatch(normalized)
        or _INDIC_UNSCOPED_BUDGET.fullmatch(normalized)
    )


_CANONICAL_SET_LIMIT = re.compile(r"set limit(?: to)? " + _BUDGET_NUMBER)


def _canonical_limit_question(text: str) -> bool:
    # Inspect original punctuation before normalization strips terminal or
    # leading punctuation. Fullwidth questions normalize to ASCII too.
    return (
        "?" in unicodedata.normalize("NFKC", text)
        and _CANONICAL_SET_LIMIT.fullmatch(_budget_text(text)) is not None
    )


def is_canonical_order_limit(text: str) -> bool:
    """Identify the existing complete literal current-order limit command.

    Only this narrow, unambiguous command can bypass model interpretation;
    the amount and scope still come from the shared literal budget grammar.
    A question or a new/compound scope is not the canonical command.
    """
    if not _CANONICAL_SET_LIMIT.fullmatch(_budget_text(text)) or _canonical_limit_question(text):
        return False
    scope, change, amount = literal_budget_claims(text)
    return scope == "order_hard_cap" and change == "set" and amount is not None


def _literal_money(text: str) -> int | None:
    if not re.fullmatch(_BUDGET_NUMBER, text):
        return None
    raw = re.search(r"\d[\d,]*", text).group()
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})", raw):
        return None
    digits = raw.replace(",", "")
    return int(digits) if len(digits) <= 7 and int(digits) <= MAX_MONEY else None


def _budget_scope(text: str) -> str | None:
    if text.startswith(("saved", "profile", "default")) or text == "future orders":
        return "saved_profile"
    if text.startswith("group"):
        return "group_limit"
    if text.startswith(("browse", "search")):
        return "browse_filter"
    if text.startswith(("order", "cart")) or text in ("limit", "cap", "this order", "this order only"):
        return "order_hard_cap"
    return None


def literal_budget_claims(text: str) -> tuple[str | None, str | None, int | None]:
    """One supported complete budget command or an exact missing-field answer.

    Literal values are authoritative only inside admitted context and the
    current/validated pending decision; this parser never grants write access.
    """
    # A bare command-shaped question asks about the limit; stripping a
    # question mark must not turn it into an affirmative policy write.
    if _canonical_limit_question(text):
        return None, None, None
    text = _budget_text(text)
    if local := _ROMAN_ORDER_BUDGET.fullmatch(text) or _INDIC_ORDER_BUDGET.fullmatch(text):
        amount = _literal_money(local["amount"])
        return ("order_hard_cap", "set", amount) if amount is not None else (None, None, None)
    if statement := _BUDGET_STATEMENT.fullmatch(text):
        amount = _literal_money(statement["amount"])
        if amount is not None:
            return ("order_hard_cap" if statement["order"] else None, "set", amount)
        return None, None, None
    if local := _ROMAN_UNSCOPED_BUDGET.fullmatch(text) or _INDIC_UNSCOPED_BUDGET.fullmatch(text):
        amount = _literal_money(local["amount"])
        return (None, "set", amount) if amount is not None else (None, None, None)
    match = _BUDGET_COMMAND.fullmatch(text)
    if match:
        scope = _budget_scope(match["scope"])
        if match["order"]:
            if scope not in (None, "order_hard_cap"):
                return None, None, None
            scope = "order_hard_cap"
        verb, relation = match["verb"], match["relation"]
        if relation == "by":
            change = "raise_by" if verb in ("raise", "increase") else "lower_by" if verb in ("lower", "decrease", "reduce") else None
        elif verb in ("raise", "increase", "lower", "decrease", "reduce") and relation != "to":
            change = None
        else:
            change = "set"
        amount = _literal_money(match["amount"]) if match["amount"] else None
        if change is None or (match["amount"] is not None and amount is None):
            return None, None, None
        return scope, change, amount
    partial = re.sub(r"^(?:for|only for) ", "", text)
    partial = re.sub(r" please[?]?$|[?]$", "", partial)
    if partial not in ("limit", "cap", "budget", "budget limit") and re.fullmatch(
        r"(?:this order(?: only)?|future orders|" + _BUDGET_SCOPE + r")", partial,
    ):
        return _budget_scope(partial), None, None
    amount = _literal_money(partial)
    return None, None, amount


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
    restaurant: str | None = Field(default=None, min_length=1, max_length=80)
    variant: str | None = Field(default=None, min_length=1, max_length=80)
    quantity: int = Field(ge=1, le=100)
    line_total: int = Field(ge=0, le=MAX_MONEY)
    currency: Literal["INR"] = "INR"

    @field_validator("label", "restaurant", "variant")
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
    lineage_revision: int | None = Field(default=None, ge=0)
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
    proof_chain: tuple[PendingProofTurn, ...] = Field(default=(), max_length=12)
    proof_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @field_validator("proof_chain", mode="before")
    @classmethod
    def _proof_tuple(cls, value):
        return _as_tuple(value)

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
        if not any(entry.request_digest == self.request_digest for entry in self.field_evidence):
            raise ValueError("Field provenance must include the origin request proof.")
        seen_proof = set()
        for entry in self.field_evidence:
            marker = (entry.field, entry.request_digest)
            if marker in seen_proof:
                raise ValueError("Field provenance entries must be unique.")
            seen_proof.add(marker)
        aliases = [item.alias for item in self.candidates]
        if len(aliases) != len(set(aliases)):
            raise ValueError("Candidate aliases must be unique.")
        private_ids = [item.private_id for item in self.candidates]
        if len(private_ids) != len(set(private_ids)):
            raise ValueError("Candidate proofs must be unique.")
        if self.lineage_revision is not None and self.lineage_revision < self.issue_turn_revision:
            raise ValueError("Question lineage revision cannot precede issuance.")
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
            for candidate in self.candidates:
                if not isinstance(candidate, CardCandidate):
                    raise TypeError("Card clarification requires card candidates.")
                index = int(candidate.alias[1:]) - 1
                if not 0 <= index < len(self.origin_result.options):
                    raise ValueError("Card candidate alias is outside the origin result.")
                if candidate.private_id != self.origin_result.options[index]:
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
            for candidate in self.candidates:
                if not isinstance(candidate, LineCandidate):
                    raise TypeError("Line clarification requires line candidates.")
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
        if self.proof_chain:
            if self.proof_digest != pending_proof_digest(self):
                raise ValueError("Question proof digest mismatch.")
            first = self.proof_chain[0]
            if first.request_digest != self.request_digest or first.origin.chat_revision != self.issue_turn_revision:
                raise ValueError("Question proof origin mismatch.")
            seen_requests = set()
            seen_keys = set()
            previous_revision = -1
            previous_at = self.created_at
            combined = []
            for entry in self.proof_chain:
                origin = entry.origin
                if (origin.actor, origin.cart, origin.scope_key, origin.generation, origin.cart_revision) != (
                    self.actor, self.cart, self.view_scope_hash, self.generation, self.expected_cart_revision,
                ) or (self.history_epoch is not None and origin.memory_epoch != self.history_epoch):
                    raise ValueError("Question proof authority mismatch.")
                if (entry.request_digest in seen_requests or origin.request_key in seen_keys
                        or origin.chat_revision <= previous_revision or not previous_at <= origin.now < self.expires_at):
                    raise ValueError("Question proof lineage must advance.")
                if origin.chat_revision > (self.lineage_revision if self.lineage_revision is not None else self.issue_turn_revision):
                    raise ValueError("Question proof occurs after its lineage.")
                seen_requests.add(entry.request_digest)
                seen_keys.add(origin.request_key)
                previous_revision = origin.chat_revision
                previous_at = origin.now
                for field in entry.fields:
                    if field.request_digest != entry.request_digest:
                        raise ValueError("Field proof request mismatch.")
                    combined.append(field)
            if tuple(combined) != self.field_evidence:
                raise ValueError("Question field lineage mismatch.")
        elif self.proof_digest is not None:
            raise ValueError("Question digest requires proof lineage.")
        budget_fields = {
            "budget_scope": ("scope", "scope", fields.budget_scope),
            "budget_change": ("change", "action", fields.budget_change),
            "budget_amount": ("amount", "money", fields.budget_amount),
        }
        for field_name, (prefix, role, value) in budget_fields.items():
            proofs = [entry for entry in self.field_evidence if entry.field == field_name]
            if proofs and (value is None or any(entry.value != f"{prefix}={value}" or entry.role != role for entry in proofs)):
                raise ValueError("Budget field proof contradicts its value.")
            if self.proof_chain and value is not None and not proofs:
                raise ValueError("Filled budget field requires proof.")
        return self


def pending_proof_digest(question) -> str:
    data = question.model_dump(mode="json", exclude={"proof_digest"}) if isinstance(question, BaseModel) else {k: v for k, v in question.items() if k != "proof_digest"}
    return _digest_json(data)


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
    unavailable_topic: str | None = Field(default=None, max_length=90)
    actor: str = Field(min_length=1, max_length=128)
    cart: str = Field(min_length=1, max_length=128)
    scope_key: str = Field(min_length=1, max_length=128)
    generation: int = Field(ge=0)
    chat_revision: int = Field(ge=0)
    cart_revision: int = Field(ge=0)
    now: float
    memory_enabled: bool = False
    memory_epoch: int | None = Field(default=None, ge=0)
    request_digest: str = Field(default="", max_length=128)
    request_key: str = Field(default="", max_length=128)
    payload_fingerprint: str = Field(default="", max_length=128)
    policy_version: int | None = Field(default=None, ge=0)
    profile_version: int | None = Field(default=None, ge=0)
    membership_version: int | None = Field(default=None, ge=0)
    state: dict[str, Any] = Field(default_factory=dict)
    visible_cards: tuple[CardSnapshot, ...] = Field(default=(), max_length=3)
    own_lines: tuple[OwnLineSnapshot, ...] = Field(default=(), max_length=20)

    @field_validator("now", mode="before")
    @classmethod
    def _now(cls, value):
        return _as_float(value)

    @field_validator("actor", "cart", "scope_key")
    @classmethod
    def _safe_scope_text(cls, value):
        return _safe_text(value)

    @field_validator("request_digest", "request_key", "payload_fingerprint")
    @classmethod
    def _safe_digest_text(cls, value):
        if not value:
            return value
        return _safe_text(value)

    @model_validator(mode="after")
    def _memory_epoch_required_when_enabled(self):
        if self.memory_enabled and self.memory_epoch is None:
            raise ValueError("Enabled memory requires an explicit epoch.")
        return self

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
    "stale_revision",
    "stale_epoch",
    "disabled_memory",
]


class ImmutableTurnContext(StrictModel):
    unavailable_topic: str | None = Field(default=None, max_length=90)
    actor: str = Field(min_length=1, max_length=128)
    cart: str = Field(min_length=1, max_length=128)
    scope_key: str = Field(min_length=1, max_length=128)
    generation: int = Field(ge=0)
    chat_revision: int = Field(ge=0)
    cart_revision: int = Field(ge=0)
    now: float
    request_digest: str = Field(min_length=1, max_length=128)
    request_key: str = Field(min_length=1, max_length=128)
    payload_fingerprint: str = Field(default="", max_length=128)
    policy_version: int | None = Field(default=None, ge=0)
    profile_version: int | None = Field(default=None, ge=0)
    membership_version: int | None = Field(default=None, ge=0)
    memory_enabled: bool
    memory_epoch: int | None = Field(default=None, ge=0)
    origin: OperationOrigin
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

    admission_digest: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("visible_options", "visible_own_lines", "retired_dish_ids", mode="before")
    @classmethod
    def _context_tuple(cls, value):
        return _as_tuple(value)

    @model_validator(mode="after")
    def _admitted_binding(self):
        if self.admission_digest != _digest_json(self.model_dump(mode="json", exclude={"admission_digest"})):
            raise ValueError("Context no longer matches admitted snapshot.")
        for field in (
            "actor", "cart", "scope_key", "generation", "chat_revision", "cart_revision",
            "request_key", "payload_fingerprint", "policy_version", "profile_version",
            "membership_version", "memory_enabled", "memory_epoch", "now",
        ):
            if getattr(self, field) != getattr(self.origin, field):
                raise ValueError("Context origin mismatch.")
        if self.memory_enabled and self.memory_epoch is None:
            raise ValueError("Enabled memory requires an epoch.")
        for epoch in (self.browse_personalization_epoch, self.pending_personalization_epoch, self.reply_personalization_epoch):
            if epoch is not None and (not self.memory_enabled or epoch != self.memory_epoch):
                raise ValueError("Context personalization epoch mismatch.")
        result = self.result_set
        expected_result = (
            result.id, result.origin_revision, result.expires,
            _digest_json(result.frame.to_legacy_dict()) if result.frame is not None else None,
        ) if result is not None else (None, None, None, None)
        if expected_result != (
            self.origin.result_id, self.origin.result_origin_revision,
            self.origin.result_expires, self.origin.result_frame_digest,
        ):
            raise ValueError("Context result origin mismatch.")
        if result is not None and (
            (result.actor, result.cart, result.scope_key, result.generation, result.cart_revision)
            != (self.actor, self.cart, self.scope_key, self.generation, self.cart_revision)
            or not 0 <= self.chat_revision - result.origin_revision <= 1
            or not self.now < result.expires <= self.now + RESULT_TTL_SECONDS
            or (result.personalization_epoch is not None
                and (not self.memory_enabled or result.personalization_epoch != self.memory_epoch))
            or (not self.memory_enabled and _history_dependent_browse(result.frame))
        ):
            raise ValueError("Context result is stale.")
        if self.visible_options and (
            result is None or tuple(item.dish_id for item in self.visible_options) != result.options
            or any(item.alias != f"O{i}" or item.quantity != result.quantity
                   for i, item in enumerate(self.visible_options, 1))
        ):
            raise ValueError("Context visible result mismatch.")
        if len({item.line_id for item in self.visible_own_lines}) != len(self.visible_own_lines) or any(
            item.alias != f"L{i}" for i, item in enumerate(self.visible_own_lines, 1)
        ):
            raise ValueError("Context visible owned-line mismatch.")
        question = self.pending if isinstance(self.pending, ClarificationQuestionV3) else None
        expected_question = (
            question.question_id, question.kind, question.issue_turn_revision, question.created_at,
            question.expires_at, question.request_digest,
        ) if question is not None else (None, None, None, None, None, None)
        if expected_question != (
            self.origin.question_id, self.origin.question_kind, self.origin.question_issue_revision,
            self.origin.question_created_at, self.origin.question_expires_at, self.origin.question_request_digest,
        ):
            raise ValueError("Context question origin mismatch.")
        if question is not None and (
            (question.actor, question.cart, question.view_scope_hash, question.generation, question.expected_cart_revision)
            != (self.actor, self.cart, self.scope_key, self.generation, self.cart_revision)
            or question.created_at > self.now or not self.now < question.expires_at <= self.now + PENDING_TTL_SECONDS
            or not 0 <= self.chat_revision - (question.lineage_revision if question.lineage_revision is not None else question.issue_turn_revision) <= 1
            or (question.history_epoch is not None and (not self.memory_enabled or question.history_epoch != self.memory_epoch))
        ):
            raise ValueError("Context question is stale.")
        if self.pending is not None and isinstance(self.pending, PendingV2Base) and (
            (self.pending.actor, self.pending.cart, self.pending.revision) != (self.actor, self.cart, self.cart_revision)
            or not self.now < self.pending.expires_at <= self.now + PENDING_TTL_SECONDS
        ):
            raise ValueError("Context legacy question is stale.")
        return self

    def minimal_context(self) -> tt.MinimalTurnContext:
        """Revalidate the admitted projection before any provider-visible copy."""
        try:
            validated = validate_internal(ImmutableTurnContext, self)
        except (TypeError, ValueError):
            raise ValueError("Invalid admitted context.") from None
        return validated._minimal_from_admitted()

    def _minimal_from_admitted(self) -> tt.MinimalTurnContext:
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


def _strip_history_fields(browse: BrowseState) -> BrowseState:
    if (
        browse.history_mode is None
        and not browse.exclude_last
    ):
        return browse
    data = browse.model_dump(mode="json")
    data["history_mode"] = None
    data["exclude_last"] = False
    data["provenance"] = {
        entry.slot: entry.source
        for entry in browse.provenance
        if entry.slot not in {"history_mode", "exclude_last"}
    }
    return BrowseState.model_validate(data)


def _history_dependent_browse(browse: BrowseState | None) -> bool:
    return bool(
        browse is not None
        and (
            browse.history_mode is not None
            or browse.exclude_last
        )
    )


def _valid_result_lineage(candidate: ResultSetState, raw: AdmittedSnapshot) -> ContextIssue | None:
    if candidate.actor is None or candidate.cart is None or candidate.scope_key is None:
        return "invalid"
    if (
        candidate.actor != raw.actor
        or candidate.cart != raw.cart
        or candidate.scope_key != raw.scope_key
    ):
        return "stale_scope"
    if candidate.origin_revision > raw.chat_revision:
        return "invalid"
    if raw.chat_revision - candidate.origin_revision > 1:
        return "stale_revision"
    return None


def build_turn_context(admitted_snapshot) -> ImmutableTurnContext:
    """Project a bounded deep-copied admitted snapshot into a pure context."""
    if isinstance(admitted_snapshot, (AdmittedSnapshot, dict)):
        raw = AdmittedSnapshot.model_validate(
            bounded_plain(admitted_snapshot, strict_unicode=False)
        )
    else:
        raise TypeError("An admitted snapshot mapping is required.")
    state = copy.deepcopy(raw.state)
    if not isinstance(state, dict):
        state = {}

    request_digest = raw.request_digest or _digest_json([
        raw.scope_key, raw.generation, raw.chat_revision, raw.cart_revision,
    ])
    request_key = raw.request_key or request_digest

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
                if not raw.memory_enabled and _history_dependent_browse(browse):
                    if any(entry.source == "inherited" for entry in browse.provenance):
                        browse = None
                        browse_issue = "disabled_memory"
                    else:
                        try:
                            browse = _strip_history_fields(browse)
                        except (ValidationError, ValueError, TypeError):
                            browse = None
                            browse_issue = "invalid"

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
                lineage_issue = _valid_result_lineage(candidate, raw)
                if lineage_issue is not None:
                    result_issue = lineage_issue
                else:
                    epoch, issue = _project_epoch(
                        candidate.personalization_epoch,
                        memory_enabled=raw.memory_enabled,
                        memory_epoch=raw.memory_epoch,
                    )
                    if issue is not None:
                        result_issue = issue
                    elif not raw.memory_enabled and _history_dependent_browse(candidate.frame):
                        result_issue = "disabled_memory"
                    else:
                        result = candidate

    visible_options = ()
    if result is not None:
        cards_by_id = {item.dish_id: item for item in raw.visible_cards}
        projected = []
        cards_valid = len(raw.visible_cards) == len(result.options)
        if cards_valid:
            for index, dish_id in enumerate(result.options, start=1):
                item = cards_by_id.get(dish_id)
                if item is None or item.quantity != result.quantity:
                    cards_valid = False
                    break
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
        if cards_valid:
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
            restaurant=item.restaurant,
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
                    elif question.expires_at > raw.now + PENDING_TTL_SECONDS:
                        pending_issue = "invalid"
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
                if all(type(raw_pending.get(field)) is str for field in ("actor", "cart", "view_scope_hash")) and (
                    raw_pending["actor"], raw_pending["cart"], raw_pending["view_scope_hash"]
                ) != (raw.actor, raw.cart, raw.scope_key):
                    pending_issue = "stale_scope"
                try:
                    question = ClarificationQuestionV3.model_validate(
                        copy.deepcopy(raw_pending)
                    )
                except (ValidationError, ValueError, TypeError):
                    question = None
                    pending_issue = pending_issue or "invalid"
                if question is not None:
                    lineage_revision = (
                        question.lineage_revision
                        if question.lineage_revision is not None
                        else question.issue_turn_revision
                    )
                    origin_result = question.origin_result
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
                    elif question.created_at > raw.now:
                        pending_issue = "invalid"
                    elif question.expires_at <= raw.now:
                        pending_issue = "expired"
                    elif (
                        question.expires_at > question.created_at + PENDING_TTL_SECONDS
                        or question.issue_turn_revision > raw.chat_revision
                        or lineage_revision > raw.chat_revision
                    ):
                        pending_issue = "invalid"
                    elif raw.chat_revision - lineage_revision > 1:
                        pending_issue = "stale_revision"
                    elif origin_result is not None and (
                        origin_result.generation != raw.generation
                        or origin_result.cart_revision != raw.cart_revision
                    ):
                        pending_issue = "invalid"
                    elif origin_result is not None:
                        lineage_issue = _valid_result_lineage(origin_result, raw)
                        if lineage_issue is not None:
                            pending_issue = lineage_issue
                        elif origin_result.expires <= raw.now:
                            pending_issue = "expired"
                        elif origin_result.expires > raw.now + RESULT_TTL_SECONDS:
                            pending_issue = "invalid"
                    if pending_issue is None and not raw.memory_enabled and (
                        question.history_epoch is not None
                        or state.get("pending_personalization_epoch") is not None
                        or _history_dependent_browse(question.source_frame)
                    ):
                        pending_issue = "disabled_memory"
                    if pending_issue is None and question.history_epoch is not None and question.history_epoch != raw.memory_epoch:
                        pending_issue = "stale_epoch"
                    if pending_issue is None and origin_result is not None and origin_result.personalization_epoch is not None:
                        epoch, issue = _project_epoch(
                            origin_result.personalization_epoch,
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
                    if pending_issue is None:
                        expected_id = question_id_for(
                            actor=question.actor,
                            cart=question.cart,
                            scope_key=question.view_scope_hash,
                            generation=question.generation,
                            issue_turn_revision=question.issue_turn_revision,
                            cart_revision=question.expected_cart_revision,
                            request_digest=question.request_digest,
                            kind=question.kind,
                            requested_field=question.requested_field,
                            original_intent=question.original_intent,
                            fields=question.fields,
                        )
                        if question.question_id != expected_id:
                            pending_issue = "invalid"
                        for entry in question.field_evidence if not question.proof_chain else ():
                            if entry.request_digest not in {
                                question.request_digest, request_digest, request_key,
                            }:
                                pending_issue = "invalid"
                                break
                    if pending_issue is None and question.proof_chain and any(
                        (turn.origin.policy_version, turn.origin.profile_version, turn.origin.membership_version)
                        != (raw.policy_version, raw.profile_version, raw.membership_version)
                        for turn in question.proof_chain
                    ):
                        pending_issue = "invalid"
                    if pending_issue is None and origin_result is not None:
                        if len(raw.visible_cards) != len(origin_result.options):
                            pending_issue = "invalid"
                        else:
                            cards_by_id = {item.dish_id: item for item in raw.visible_cards}
                            for index, dish_id in enumerate(origin_result.options, start=1):
                                card = cards_by_id.get(dish_id)
                                if card is None or card.quantity != origin_result.quantity:
                                    pending_issue = "invalid"
                                    break
                    if pending_issue is None and question.kind == "which_card":
                        cards_by_id = {item.dish_id: item for item in raw.visible_cards}
                        previous_index = -1
                        for candidate in question.candidates:
                            index = int(candidate.alias[1:]) - 1
                            if index <= previous_index or index >= len(origin_result.options):
                                pending_issue = "invalid"
                                break
                            previous_index = index
                            card = cards_by_id.get(candidate.private_id)
                            if (
                                card is None
                                or candidate.private_id != origin_result.options[index]
                                or card.label != candidate.label
                                or card.restaurant != candidate.restaurant
                                or card.variant != candidate.variant
                                or card.unit_price != candidate.unit_price
                                or card.eta_minutes != candidate.eta_minutes
                                or card.quantity != candidate.quantity
                            ):
                                pending_issue = "invalid"
                                break
                    if pending_issue is None and question.kind in ("which_owned_line", "confirm_clear_own"):
                        previous_index = -1
                        for candidate in question.candidates:
                            index = int(candidate.alias[1:]) - 1
                            if index <= previous_index or index >= len(raw.own_lines):
                                pending_issue = "invalid"
                                break
                            previous_index = index
                            line = raw.own_lines[index]
                            if (
                                line.line_id != candidate.private_id
                                or line.dish_id != candidate.dish_id
                                or line.label != candidate.label
                                or line.quantity != candidate.quantity
                                or line.line_total != candidate.line_total
                                or line.variant != candidate.variant
                                or line.restaurant != candidate.restaurant
                            ):
                                pending_issue = "invalid"
                                break
                    if pending_issue is None and question.origin_line is not None:
                        line = question.origin_line
                        if not any(
                            item.line_id == line.line_id
                            and item.dish_id == line.dish_id
                            and item.quantity == line.quantity
                            and item.line_total == line.line_total
                            and item.variant == line.variant
                            and item.restaurant == line.restaurant
                            and item.label == line.label
                            for item in raw.own_lines
                        ):
                            pending_issue = "invalid"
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
    result_frame_digest = (
        _digest_json(result.frame.to_legacy_dict())
        if result is not None and result.frame is not None
        else None
    )
    question = pending if isinstance(pending, ClarificationQuestionV3) else None
    origin = OperationOrigin(
        actor=raw.actor,
        cart=raw.cart,
        scope_key=raw.scope_key,
        generation=raw.generation,
        chat_revision=raw.chat_revision,
        cart_revision=raw.cart_revision,
        request_key=request_key,
        payload_fingerprint=raw.payload_fingerprint,
        policy_version=raw.policy_version,
        profile_version=raw.profile_version,
        membership_version=raw.membership_version,
        memory_enabled=raw.memory_enabled,
        memory_epoch=raw.memory_epoch,
        now=raw.now,
        result_id=result.id if result is not None else None,
        result_origin_revision=result.origin_revision if result is not None else None,
        result_expires=result.expires if result is not None else None,
        result_frame_digest=result_frame_digest,
        question_id=question.question_id if question is not None else None,
        question_kind=question.kind if question is not None else None,
        question_issue_revision=question.issue_turn_revision if question is not None else None,
        question_created_at=question.created_at if question is not None else None,
        question_expires_at=question.expires_at if question is not None else None,
        question_request_digest=question.request_digest if question is not None else None,
    )

    projected = ImmutableTurnContext.model_construct(
        unavailable_topic=raw.unavailable_topic,
        actor=raw.actor,
        cart=raw.cart,
        scope_key=raw.scope_key,
        generation=raw.generation,
        chat_revision=raw.chat_revision,
        cart_revision=raw.cart_revision,
        now=raw.now,
        request_digest=request_digest,
        request_key=request_key,
        payload_fingerprint=raw.payload_fingerprint,
        policy_version=raw.policy_version,
        profile_version=raw.profile_version,
        membership_version=raw.membership_version,
        memory_enabled=raw.memory_enabled,
        memory_epoch=raw.memory_epoch,
        origin=origin,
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
    data = projected.model_dump(mode="json", exclude={"admission_digest"})
    data["admission_digest"] = _digest_json(data)
    return ImmutableTurnContext.model_validate(data)
