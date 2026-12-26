"""P6 pure read-only activation gate and lossless legacy browse bridge.

Default mode is legacy/OFF. This module only maps validated read plans,
clarifications, acknowledgements and nonfinancial declines into typed inert
commands; it never writes, executes commerce/tools, calls providers/network,
creates capabilities or imports production DB/agent/browse modules.
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from genie.state_resolver import Resolution
from genie.turn_context import (
    MAX_MONEY,
    BrowseState,
    BudgetQuestionV2,
    CheckoutFirstV2,
    CheckoutSecondV2,
    ImmutableTurnContext,
    validate_internal,
)

ENV_MODE = "GENIE_TURN_READS"
REASON_RE = r"^[a-z][a-z0-9_]*$"


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False,
        revalidate_instances="always",
    )


class UnsupportedLegacyFilter(ValueError):
    def __init__(self, reason, required_field):
        self.reason = reason
        self.required_field = required_field
        super().__init__(reason)


def read_mode(environ=None) -> Literal["legacy", "shadow", "active"]:
    env = os.environ if environ is None else environ
    value = env.get(ENV_MODE, "legacy")
    if value == "active":
        return "active"
    if value == "shadow":
        return "shadow"
    return "legacy"


def read_activation_enabled(environ=None) -> bool:
    return read_mode(environ) == "active"


def _checked_browse(browse):
    if not isinstance(browse, BrowseState):
        raise TypeError("A projected BrowseState is required.")
    return validate_internal(BrowseState, browse)


def _legacy_provenance(browse: BrowseState) -> dict:
    allowed = {
        "query", "cuisine", "restaurant", "spend", "money", "add_on",
        "quantity", "spice", "min_spice", "max_spice", "min_dish_rating",
        "min_restaurant_rating", "rating_pending", "exclude_cheapest",
        "minutes", "diet", "city", "history_mode", "exclude_last",
        "excluded_restaurant", "excluded_dish",
    }
    result = {}
    for entry in browse.provenance:
        if entry.slot in allowed:
            result[entry.slot] = entry.source
        elif entry.slot == "ranking" and "exclude_cheapest" not in result:
            result["exclude_cheapest"] = entry.source
    return result


def legacy_browse_task(browse: BrowseState | None) -> dict | None:
    """Map projected browse state to the exact legacy BrowseTask shape.

    Exclusive integer INR bounds are normalized exactly once. Filters the
    frozen legacy shape cannot express raise UnsupportedLegacyFilter instead
    of silently dropping or rounding them.
    """
    if browse is None:
        return None
    browse = _checked_browse(browse)
    if browse.max_dish_rating is not None or browse.max_restaurant_rating is not None:
        raise UnsupportedLegacyFilter("legacy_bridge_unsupported_filter", "rating")
    if browse.ranking_mode not in (None, "default"):
        raise UnsupportedLegacyFilter("legacy_bridge_unsupported_filter", "subject")
    if browse.minimum_minutes is not None:
        raise UnsupportedLegacyFilter("legacy_bridge_unsupported_filter", "time")

    max_minutes = (
        browse.maximum_minutes
        if browse.maximum_minutes is not None
        else browse.minutes
    )
    if max_minutes is not None and not (0 <= max_minutes <= 1440):
        raise UnsupportedLegacyFilter("legacy_bridge_unsupported_filter", "time")

    spend = browse.spend
    add_on = browse.add_on
    money = None
    if browse.money is not None:
        source = browse.money
        minimum = source.minimum
        maximum = source.maximum
        if minimum is not None and not source.minimum_inclusive:
            minimum += 1
        if maximum is not None and not source.maximum_inclusive:
            maximum -= 1
        if maximum is not None and maximum < 0:
            raise UnsupportedLegacyFilter("empty_money_interval", "money")
        if minimum is not None and minimum > MAX_MONEY:
            raise UnsupportedLegacyFilter("money_overflow", "money")
        if minimum is not None and maximum is not None and minimum > maximum:
            raise UnsupportedLegacyFilter("empty_money_interval", "money")
        money = {
            "minimum": minimum,
            "maximum": maximum,
            "scope": source.scope,
        }
        spend = maximum if source.scope == "total" else None
        if source.scope == "remaining":
            add_on = True
    return {
        "query": browse.query,
        "topic_status": browse.topic_status,
        "cuisine": browse.cuisine,
        "restaurant": browse.restaurant,
        "spend": spend,
        "money": money,
        "add_on": add_on,
        "quantity": browse.quantity,
        "spice": browse.spice,
        "language": browse.language,
        "lowest_total": browse.lowest_total,
        "minutes": max_minutes,
        "min_spice": browse.min_spice,
        "max_spice": browse.max_spice,
        "min_dish_rating": (
            None if browse.min_dish_rating is None else float(browse.min_dish_rating)
        ),
        "min_restaurant_rating": (
            None if browse.min_restaurant_rating is None
            else float(browse.min_restaurant_rating)
        ),
        "rating_pending": browse.rating_pending,
        "exclude_cheapest": browse.exclude_cheapest,
        "excluded_cheapest_price": browse.excluded_cheapest_price,
        "diet": browse.diet,
        "city": browse.city,
        "restaurant_id": browse.restaurant_id,
        "excluded_restaurant": browse.excluded_restaurant,
        "excluded_dish": browse.excluded_dish,
        "history_mode": browse.history_mode,
        "exclude_last": browse.exclude_last,
        "venues": list(browse.venues),
        "provenance": _legacy_provenance(browse),
    }


def _history_dependent(browse: BrowseState | None) -> bool:
    return bool(
        browse is not None
        and (
            browse.history_mode is not None
            or browse.exclude_last
            or any(entry.source == "inherited" for entry in browse.provenance)
        )
    )


class ReadTurnCommand(StrictModel):
    kind: Literal["read_plan", "clarify", "ack", "decline", "reject"]
    reason: str = Field(min_length=1, max_length=64, pattern=REASON_RE)
    required_field: str | None = Field(
        default=None, min_length=1, max_length=40, pattern=REASON_RE
    )
    browse: BrowseState | None = None
    purpose: Literal["browse", "additional"] = "browse"
    limit: int | None = Field(default=None, ge=0, le=1_000_000)
    available: int | None = Field(default=None, ge=0, le=1_000_000)
    browse_spend: int | None = Field(default=None, ge=0, le=1_000_000)
    quantity: int | None = Field(default=None, ge=1, le=100)
    allow_other_dish: bool = False
    writes_allowed: Literal[False] = False

    @model_validator(mode="after")
    def _read_only_contract(self):
        if self.kind == "read_plan" and self.browse is None:
            raise ValueError("A read plan requires validated browse context.")
        if self.kind in ("clarify", "ack", "decline", "reject") and self.browse is not None:
            raise ValueError("Non-plan commands cannot carry browse authority.")
        return self

    def legacy_browse_task(self):
        return legacy_browse_task(self.browse)


def _reject(reason: str) -> ReadTurnCommand:
    return ReadTurnCommand(kind="reject", reason=reason)


def prepare_read_turn(resolution, context) -> ReadTurnCommand:
    """Validate a P2 resolution for read-only activation without any write."""
    if not isinstance(resolution, (Resolution, dict)):
        return _reject("invalid_input")
    try:
        resolution = validate_internal(Resolution, resolution)
    except Exception:  # noqa: BLE001 - corrupted resolution fails closed
        return _reject("invalid_input")
    if not isinstance(context, (ImmutableTurnContext, dict)):
        return _reject("invalid_input")
    try:
        context = validate_internal(ImmutableTurnContext, context)
    except Exception:  # noqa: BLE001 - corrupted context fails closed
        return _reject("invalid_input")
    if isinstance(context.pending, (BudgetQuestionV2, CheckoutFirstV2, CheckoutSecondV2)):
        return _reject("legacy_financial_pending_requires_established_path")
    decision = resolution.decision
    kind = decision.kind
    if kind == "would_mutate":
        return _reject("read_only_activation_rejects_mutation")
    if kind == "read_plan":
        browse = getattr(decision, "browse", None)
        if browse is None or not isinstance(browse, BrowseState):
            return _reject("invalid_input")
        try:
            browse = _checked_browse(browse)
        except Exception:  # noqa: BLE001 - malformed read context fails closed
            return _reject("invalid_input")
        if decision.reason == "read_history" and not context.memory_enabled:
            return _reject("memory_disabled")
        if not context.memory_enabled and _history_dependent(browse):
            return _reject("memory_disabled")
        if not context.memory_enabled and context.browse_context is not None and _history_dependent(context.browse_context):
            return _reject("memory_disabled")
        try:
            legacy_browse_task(browse)
        except UnsupportedLegacyFilter as exc:
            return ReadTurnCommand(
                kind="clarify",
                reason="legacy_bridge_unsupported_filter",
                required_field=exc.required_field,
            )
        return ReadTurnCommand(
            kind="read_plan",
            reason=decision.reason,
            browse=browse,
            purpose=getattr(decision, "purpose", "browse"),
            limit=getattr(decision, "limit", None),
            available=getattr(decision, "available", None),
            browse_spend=getattr(decision, "browse_spend", None),
            quantity=getattr(decision, "quantity", None),
            allow_other_dish=getattr(decision, "allow_other_dish", False),
        )
    if kind == "clarify":
        return ReadTurnCommand(
            kind="clarify",
            reason=decision.reason,
            required_field=getattr(decision, "required_field", None),
        )
    if kind == "reject":
        return ReadTurnCommand(kind="reject", reason=decision.reason)
    if kind == "ack":
        command_kind = "decline" if getattr(decision, "ack_kind", None) == "decline" else "ack"
        return ReadTurnCommand(kind=command_kind, reason=decision.reason)
    return _reject("unsupported_action")
