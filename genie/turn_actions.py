"""P7 pure natural-write request mapping to existing commerce operation args.

Maps only fresh P3 hypothetical plans into inert single-operation request data
for existing commerce.change/MCP/direct_write guarded execution. This module
contains no DB/tool/network/execution function, writes nothing, creates no
approval/quote/challenge tokens and keeps clear-own/saved-profile separate.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from genie.turn_compiler import AuthoritativeFacts, CompileWouldMutate
from genie.turn_context import ImmutableTurnContext, build_turn_context

REASON_RE = r"^[a-z][a-z0-9_]*$"

__all__ = [
    "AuthoritativeFacts",
    "ImmutableTurnContext",
    "SavedBudgetHandoff",
    "WriteClarify",
    "WriteDecision",
    "WriteReject",
    "WriteRequest",
    "build_saved_budget_handoff",
    "build_turn_context",
    "plan_write",
]


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False,
        revalidate_instances="always",
    )


def _as_tuple(value):
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    raise ValueError("A JSON array is required.")


def _preconditions(*groups) -> tuple[str, ...]:
    result = []
    for group in groups:
        for item in group or ():
            if item not in result:
                result.append(item)
    for required in (
        "current_scope", "current_revision", "existing_commerce_revalidation",
        "atomic_receipt",
    ):
        if required not in result:
            result.append(required)
    return tuple(result)


class WriteRequest(StrictModel):
    kind: Literal["write_request"] = "write_request"
    operation: Literal["add", "set", "remove", "swap", "limit"]
    cart_id: str = Field(min_length=1, max_length=128)
    expected_revision: int = Field(ge=0)
    dish_id: str | None = Field(default=None, pattern=r"^D\d{4}$")
    line_id: str | None = Field(default=None, min_length=1, max_length=128)
    quantity: int | None = Field(default=None, ge=1, le=100)
    new_limit: int | None = Field(default=None, ge=0, le=1_000_000)
    preconditions: tuple[str, ...] = Field(default=(), max_length=32)
    atomic: Literal[True] = True
    requires_receipt: Literal[True] = True

    @field_validator("preconditions", mode="before")
    @classmethod
    def _preconditions_tuple(cls, value):
        if value is None:
            return ()
        return _as_tuple(value)

    @field_validator("preconditions")
    @classmethod
    def _codes(cls, value):
        for item in value:
            if not re.fullmatch(REASON_RE, item):
                raise ValueError("Invalid precondition code.")
        return value

    @model_validator(mode="after")
    def _operation_contract(self):
        if self.operation == "add":
            if self.dish_id is None or self.quantity is None:
                raise ValueError("Add requires dish and quantity.")
        elif self.operation in ("set", "swap"):
            if self.line_id is None or self.quantity is None:
                raise ValueError("Line edit requires line and quantity.")
            if self.operation == "swap" and self.dish_id is None:
                raise ValueError("Swap requires replacement dish.")
        elif self.operation == "remove":
            if self.line_id is None:
                raise ValueError("Remove requires line.")
        elif self.operation == "limit" and self.new_limit is None:
            raise ValueError("Limit requires new_limit.")
        return self

    def commerce_args(self) -> dict:
        if self.operation == "add":
            return {
                "operation": "add", "cart_id": self.cart_id,
                "expected_revision": self.expected_revision,
                "dish_id": self.dish_id, "quantity": self.quantity,
            }
        if self.operation == "set":
            return {
                "operation": "set", "cart_id": self.cart_id,
                "expected_revision": self.expected_revision,
                "line_id": self.line_id, "quantity": self.quantity,
            }
        if self.operation == "remove":
            return {
                "operation": "remove", "cart_id": self.cart_id,
                "expected_revision": self.expected_revision,
                "line_id": self.line_id,
            }
        if self.operation == "swap":
            return {
                "operation": "swap", "cart_id": self.cart_id,
                "expected_revision": self.expected_revision,
                "line_id": self.line_id, "dish_id": self.dish_id,
                "quantity": self.quantity,
            }
        return {
            "operation": "limit", "cart_id": self.cart_id,
            "expected_revision": self.expected_revision,
            "new_limit": self.new_limit,
        }


class WriteClarify(StrictModel):
    kind: Literal["clarify"] = "clarify"
    reason: str = Field(min_length=1, max_length=64, pattern=REASON_RE)
    required_field: str | None = Field(
        default=None, min_length=1, max_length=40, pattern=REASON_RE
    )


class WriteReject(StrictModel):
    kind: Literal["reject"] = "reject"
    reason: str = Field(min_length=1, max_length=64, pattern=REASON_RE)
    blocked_reason: str | None = Field(
        default=None, min_length=1, max_length=64, pattern=REASON_RE
    )


WriteDecision = Annotated[
    WriteRequest | WriteClarify | WriteReject,
    Field(discriminator="kind"),
]


class SavedBudgetHandoff(StrictModel):
    kind: Literal["saved_budget_handoff"] = "saved_budget_handoff"
    actor: str = Field(min_length=1, max_length=128)
    expected_profile_version: int = Field(ge=0)
    amount: int = Field(ge=0, le=1_000_000)
    scope_key: str = Field(min_length=1, max_length=128)
    preconditions: tuple[str, ...] = Field(default=(), max_length=32)
    executed: Literal[False] = False

    @field_validator("preconditions", mode="before")
    @classmethod
    def _preconditions_tuple(cls, value):
        if value is None:
            return ()
        return _as_tuple(value)

    @model_validator(mode="after")
    def _handoff_contract(self):
        if "sorted_cart_locks" not in self.preconditions or "account_profile_guard" not in self.preconditions:
            raise ValueError("Saved budget handoff requires account/profile lock preconditions.")
        return self


def _reject(reason: str, blocked_reason: str | None = None) -> WriteReject:
    return WriteReject(reason=reason, blocked_reason=blocked_reason)


def _facts(facts) -> AuthoritativeFacts:
    if isinstance(facts, AuthoritativeFacts):
        return AuthoritativeFacts.model_validate(facts.model_dump(mode="json"))
    return AuthoritativeFacts.model_validate(facts)


def _line_map(facts: AuthoritativeFacts):
    return {item.line_id: item for item in facts.lines}


def _menu_map(facts: AuthoritativeFacts):
    return {item.dish_id: item for item in facts.menu}


def _compute_total(facts: AuthoritativeFacts, *, exclude_line=None, target_dish_id=None,
                   target_quantity=None, target_line_id=None):
    menu = _menu_map(facts)
    total = 0
    for item in facts.lines:
        if item.line_id == exclude_line:
            continue
        dish = menu.get(item.dish_id)
        if dish is None:
            return None
        if item.line_id == target_line_id:
            total += dish.unit_price * target_quantity
        else:
            total += dish.unit_price * item.quantity
    if target_dish_id is not None and target_line_id is None:
        dish = menu.get(target_dish_id)
        if dish is None:
            return None
        total += dish.unit_price * target_quantity
    return total


def plan_write(compiled_plan, context, facts) -> WriteDecision:
    """Map one fresh P3 plan to existing commerce args or terminal refusal."""
    if not isinstance(compiled_plan, CompileWouldMutate):
        return _reject("not_would_mutate")
    if not isinstance(context, ImmutableTurnContext):
        return _reject("invalid_input")
    try:
        f = _facts(facts)
    except Exception:  # noqa: BLE001 - invalid facts fail closed
        return _reject("invalid_input")

    if compiled_plan.operation == "clear_own":
        return _reject("clear_own_not_enabled", compiled_plan.blocked_reason or "clear_own_not_enabled")
    if compiled_plan.status != "hypothetical":
        return _reject("compile_blocked", compiled_plan.blocked_reason)

    if (
        context.actor != f.actor
        or context.cart != f.cart
        or context.scope_key != f.scope_key
        or context.generation != f.generation
        or context.chat_revision != f.chat_revision
        or context.cart_revision != f.cart_revision
    ):
        return _reject("stale_scope")
    if f.closed:
        return _reject("closed_cart")
    if f.is_group and not f.is_member:
        return _reject("role_not_permitted")

    op = compiled_plan.operation
    preconditions = _preconditions(compiled_plan.preconditions, ("existing_commerce_revalidation",))

    if op == "budget_change":
        scope = compiled_plan.budget_scope
        if scope == "unspecified" or scope is None:
            return WriteClarify(reason="budget_scope_missing", required_field="budget_scope")
        if compiled_plan.budget_amount is None:
            return WriteClarify(reason="budget_amount_missing", required_field="budget_amount")
        if scope == "saved_profile":
            return _reject("saved_profile_requires_existing_route")
        if scope == "browse_filter" or scope not in ("order_hard_cap", "group_limit"):
            return _reject("invalid_budget_scope")
        if scope == "group_limit" and not f.is_group:
            return _reject("group_scope_missing")
        if not f.is_host:
            return _reject("role_not_permitted")
        if compiled_plan.resulting_budget_limit is None:
            return _reject("invalid_plan_arithmetic")
        amount = compiled_plan.budget_amount
        if compiled_plan.budget_change == "raise_by":
            if f.hard_cap is None:
                return _reject("stale_plan_arithmetic")
            expected = f.hard_cap + amount
        elif compiled_plan.budget_change == "lower_by":
            if f.hard_cap is None:
                return _reject("stale_plan_arithmetic")
            expected = f.hard_cap - amount
        else:
            expected = amount
        if expected != compiled_plan.resulting_budget_limit or expected < 0 or expected > 1_000_000:
            return _reject("stale_plan_arithmetic")
        return WriteRequest(
            operation="limit",
            cart_id=f.cart,
            expected_revision=f.cart_revision,
            new_limit=expected,
            preconditions=preconditions,
        )

    lines = _line_map(f)
    menu = _menu_map(f)
    target_line = None
    if op in ("set_total", "increment", "decrement", "multiply", "remove", "swap"):
        target_line = lines.get(compiled_plan.target_line_id)
        if target_line is None:
            return _reject("target_not_found")
        if compiled_plan.target_dish_id is not None and compiled_plan.target_dish_id != target_line.dish_id:
            return _reject("target_dish_mismatch")
        if target_line.contributor != f.actor:
            return _reject("target_not_owned")

    if op == "add":
        dish_id = compiled_plan.target_dish_id
        if dish_id is None or dish_id not in menu:
            return _reject("target_not_found")
        quantity = compiled_plan.quantity if compiled_plan.quantity is not None else 1
        matching = next(
            (
                item for item in f.lines
                if item.contributor == f.actor
                and item.dish_id == dish_id
                and item.shared is False
            ),
            None,
        )
        resulting = (matching.quantity if matching is not None else 0) + quantity
        if compiled_plan.resulting_quantity is not None and compiled_plan.resulting_quantity != resulting:
            return _reject("invalid_plan_arithmetic")
        if resulting > 100:
            return _reject("quantity_out_of_range")
        computed_total = (
            _compute_total(f, target_line_id=matching.line_id, target_quantity=resulting)
            if matching is not None
            else _compute_total(f, target_dish_id=dish_id, target_quantity=quantity)
        )
        if compiled_plan.new_total is not None and computed_total != compiled_plan.new_total:
            return _reject("invalid_plan_arithmetic")
        return WriteRequest(
            operation="add",
            cart_id=f.cart,
            expected_revision=f.cart_revision,
            dish_id=dish_id,
            quantity=quantity,
            preconditions=preconditions,
        )

    if op in ("set_total", "increment", "decrement", "multiply"):
        if target_line is None:
            return _reject("target_not_found")
        if op == "set_total":
            if compiled_plan.quantity is None:
                return _reject("invalid_plan_arithmetic")
            resulting = compiled_plan.quantity
        elif op == "increment":
            if compiled_plan.quantity is None:
                return _reject("invalid_plan_arithmetic")
            resulting = target_line.quantity + compiled_plan.quantity
        elif op == "decrement":
            if compiled_plan.quantity is None:
                return _reject("invalid_plan_arithmetic")
            resulting = target_line.quantity - compiled_plan.quantity
        else:
            if compiled_plan.factor is None:
                return _reject("invalid_plan_arithmetic")
            resulting = target_line.quantity * compiled_plan.factor
        if compiled_plan.resulting_quantity is not None and compiled_plan.resulting_quantity != resulting:
            return _reject("invalid_plan_arithmetic")
        if resulting < 1 or resulting > 100:
            return _reject("quantity_out_of_range")
        computed_total = _compute_total(
            f, target_line_id=target_line.line_id, target_quantity=resulting
        )
        if compiled_plan.new_total is not None and computed_total != compiled_plan.new_total:
            return _reject("invalid_plan_arithmetic")
        return WriteRequest(
            operation="set",
            cart_id=f.cart,
            expected_revision=f.cart_revision,
            line_id=target_line.line_id,
            quantity=resulting,
            preconditions=preconditions,
        )

    if op == "remove":
        if target_line is None:
            return _reject("target_not_found")
        computed_total = _compute_total(f, exclude_line=target_line.line_id)
        if compiled_plan.new_total is not None and computed_total != compiled_plan.new_total:
            return _reject("invalid_plan_arithmetic")
        return WriteRequest(
            operation="remove",
            cart_id=f.cart,
            expected_revision=f.cart_revision,
            line_id=target_line.line_id,
            preconditions=preconditions,
        )

    if op == "swap":
        if target_line is None:
            return _reject("target_not_found")
        replacement = compiled_plan.replacement_dish_id
        if replacement is None or replacement not in menu:
            return _reject("target_not_found")
        if compiled_plan.quantity is None:
            return _reject("invalid_plan_arithmetic")
        resulting = compiled_plan.quantity
        if compiled_plan.resulting_quantity is not None and compiled_plan.resulting_quantity != resulting:
            return _reject("invalid_plan_arithmetic")
        total = 0
        for item in f.lines:
            if item.line_id == target_line.line_id:
                continue
            dish = menu.get(item.dish_id)
            if dish is None:
                return _reject("invalid_plan_arithmetic")
            total += dish.unit_price * item.quantity
        total += menu[replacement].unit_price * resulting
        if compiled_plan.new_total is not None and compiled_plan.new_total != total:
            return _reject("invalid_plan_arithmetic")
        return WriteRequest(
            operation="swap",
            cart_id=f.cart,
            expected_revision=f.cart_revision,
            line_id=target_line.line_id,
            dish_id=replacement,
            quantity=resulting,
            preconditions=preconditions,
        )

    return _reject("unsupported_action")


def build_saved_budget_handoff(
    *,
    actor,
    expected_profile_version,
    amount,
    scope_key,
    is_group=False,
    is_host=True,
):
    if is_group and not is_host:
        return _reject("role_not_permitted")
    if type(expected_profile_version) is not int or expected_profile_version < 0:
        return _reject("invalid_profile_version")
    try:
        return SavedBudgetHandoff(
            actor=actor,
            expected_profile_version=expected_profile_version,
            amount=amount,
            scope_key=scope_key,
            preconditions=("sorted_cart_locks", "account_profile_guard", "current_policy"),
        )
    except Exception:  # noqa: BLE001 - invalid handoff fails closed
        return _reject("invalid_handoff")
