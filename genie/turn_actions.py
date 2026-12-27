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

from genie.turn_compiler import (
    AuthoritativeFacts,
    CompileWouldMutate,
    _basket_candidate_blockers,
    _cap_check,
    _facts_fingerprint,
    _origin_authority_matches,
    _scope_issue,
    _validate_cart,
    compile_plan,
)
from genie.turn_context import (
    ImmutableTurnContext,
    build_turn_context,
    validate_internal,
)

REASON_RE = r"^[a-z][a-z0-9_]*$"
_KNOWN_PRECONDITIONS = {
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
    "policy_checked",
    "quantity_arithmetic",
    "budget_arithmetic",
    "existing_lines_preserved",
    "existing_commerce_revalidation",
}
_BASE_PRECONDITIONS = {
    "current_scope",
    "current_generation",
    "current_revision",
    "current_policy",
    "literal_evidence",
    "policy_checked",
    "atomic_receipt",
}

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


def _preconditions(*groups) -> tuple[str, ...]:
    result = []
    for group in groups:
        for item in group or ():
            if item not in result:
                result.append(item)
    for required in (
        "current_scope",
        "current_revision",
        "existing_commerce_revalidation",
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
        fields = {
            "add": {"dish_id", "quantity"},
            "set": {"line_id", "quantity"},
            "remove": {"line_id"},
            "swap": {"line_id", "dish_id", "quantity"},
            "limit": {"new_limit"},
        }[self.operation]
        supplied = {
            name
            for name in ("dish_id", "line_id", "quantity", "new_limit")
            if getattr(self, name) is not None
        }
        if supplied != fields:
            raise ValueError("Unexpected fields for operation.")
        return self

    def commerce_args(self) -> dict:
        if self.operation == "add":
            return {
                "operation": "add",
                "cart_id": self.cart_id,
                "expected_revision": self.expected_revision,
                "dish_id": self.dish_id,
                "quantity": self.quantity,
            }
        if self.operation == "set":
            return {
                "operation": "set",
                "cart_id": self.cart_id,
                "expected_revision": self.expected_revision,
                "line_id": self.line_id,
                "quantity": self.quantity,
            }
        if self.operation == "remove":
            return {
                "operation": "remove",
                "cart_id": self.cart_id,
                "expected_revision": self.expected_revision,
                "line_id": self.line_id,
            }
        if self.operation == "swap":
            return {
                "operation": "swap",
                "cart_id": self.cart_id,
                "expected_revision": self.expected_revision,
                "line_id": self.line_id,
                "dish_id": self.dish_id,
                "quantity": self.quantity,
            }
        return {
            "operation": "limit",
            "cart_id": self.cart_id,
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
    intent: Literal["saved_profile_budget_update"] = "saved_profile_budget_update"
    actor: str = Field(min_length=1, max_length=128)
    expected_profile_version: int = Field(ge=0)
    amount: int = Field(ge=0, le=1_000_000)
    scope_key: str = Field(min_length=1, max_length=128)
    account_scope: Literal["self"] = "self"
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
        if (
            "sorted_cart_locks" not in self.preconditions
            or "account_profile_guard" not in self.preconditions
        ):
            raise ValueError(
                "Saved budget handoff requires account/profile lock preconditions."
            )
        return self


def _reject(reason: str, blocked_reason: str | None = None) -> WriteReject:
    return WriteReject(reason=reason, blocked_reason=blocked_reason)


def _line_map(facts: AuthoritativeFacts):
    return {item.line_id: item for item in facts.lines}


def _menu_map(facts: AuthoritativeFacts):
    return {item.dish_id: item for item in facts.menu}


def _shape_issue(plan: CompileWouldMutate, facts: AuthoritativeFacts) -> str | None:
    op = plan.operation
    if not plan.selected_evidence:
        return "missing_evidence"
    if plan.remaining_blockers and op != "remove":
        return "compile_blocked"
    if plan.new_total is None:
        return "invalid_plan_arithmetic"
    if op not in ("budget_change", "clear_own") and plan.resulting_quantity is None:
        return "invalid_plan_arithmetic"
    if op == "add":
        if (
            plan.target_dish_id is None
            or plan.replacement_dish_id is not None
            or plan.factor is not None
            or plan.budget_scope is not None
            or plan.budget_change is not None
            or plan.budget_amount is not None
            or plan.resulting_budget_limit is not None
        ):
            return "invalid_plan_shape"
        if plan.quantity is not None and plan.quantity < 1:
            return "invalid_plan_arithmetic"
    elif op in ("set_total", "increment", "decrement", "multiply"):
        if (
            plan.target_line_id is None
            or plan.target_dish_id is None
            or plan.replacement_dish_id is not None
            or plan.budget_scope is not None
            or plan.budget_change is not None
            or plan.budget_amount is not None
            or plan.resulting_budget_limit is not None
        ):
            return "invalid_plan_shape"
        if op == "multiply":
            if plan.factor is None or plan.quantity is not None:
                return "invalid_plan_arithmetic"
        elif plan.quantity is None or plan.factor is not None:
            return "invalid_plan_arithmetic"
    elif op == "remove":
        if (
            plan.target_line_id is None
            or plan.target_dish_id is None
            or plan.replacement_dish_id is not None
            or plan.quantity is not None
            or plan.factor is not None
            or plan.budget_scope is not None
            or plan.budget_change is not None
            or plan.budget_amount is not None
            or plan.resulting_budget_limit is not None
        ):
            return "invalid_plan_shape"
    elif op == "swap":
        if (
            plan.target_line_id is None
            or plan.target_dish_id is None
            or plan.replacement_dish_id is None
            or plan.factor is not None
            or plan.budget_scope is not None
            or plan.budget_change is not None
            or plan.budget_amount is not None
            or plan.resulting_budget_limit is not None
        ):
            return "invalid_plan_shape"
        if plan.quantity is not None and plan.quantity < 1:
            return "invalid_plan_arithmetic"
    elif op == "budget_change" and (
        plan.target_dish_id is not None
        or plan.target_line_id is not None
        or plan.replacement_dish_id is not None
        or plan.quantity is not None
        or plan.factor is not None
        or plan.resulting_quantity is not None
        or plan.budget_scope not in ("order_hard_cap", "group_limit")
        or plan.budget_change not in ("set", "raise_by", "lower_by")
        or plan.budget_amount is None
        or plan.resulting_budget_limit is None
    ):
        return "invalid_plan_shape"
    return None


def _precondition_issue(plan: CompileWouldMutate) -> str | None:
    if not plan.preconditions:
        return "invalid_preconditions"
    if not set(plan.preconditions) <= _KNOWN_PRECONDITIONS:
        return "invalid_preconditions"
    required = set(_BASE_PRECONDITIONS)
    if plan.operation == "add":
        required |= {"quantity_arithmetic", "budget_arithmetic"}
    elif plan.operation in ("set_total", "increment", "decrement", "multiply", "swap"):
        required |= {"actor_ownership", "quantity_arithmetic", "budget_arithmetic"}
    elif plan.operation == "remove":
        required |= {"actor_ownership", "quantity_arithmetic"}
    elif plan.operation == "budget_change":
        required |= {"role_authority", "budget_arithmetic"}
    if not required <= set(plan.preconditions):
        return "invalid_preconditions"
    return None


def _result_source_issue(
    plan: CompileWouldMutate, context: ImmutableTurnContext
) -> str | None:
    if plan.origin_result_id is None:
        return None
    if context.result_issue is not None:
        return "stale_result_reference"
    source = context.result_set
    if source is None and context.pending is not None:
        source = getattr(context.pending, "origin_result", None)
    if (
        source is None
        or source.id != plan.origin_result_id
        or source.generation != context.generation
        or source.cart_revision != context.cart_revision
        or source.expires <= context.now
    ):
        return "stale_result_reference"
    if (
        plan.origin_generation is not None
        and plan.origin_generation != context.generation
    ):
        return "stale_result_reference"
    if (
        plan.origin_cart_revision is not None
        and plan.origin_cart_revision != context.cart_revision
    ):
        return "stale_result_reference"
    if plan.origin_quantity is not None and source.quantity != plan.origin_quantity:
        return "stale_result_reference"
    if plan.origin_spend != source.spend:
        return "stale_result_reference"
    if plan.source_frame is not None and source.frame != plan.source_frame:
        return "stale_result_reference"
    proof_dish = (
        plan.replacement_dish_id if plan.operation == "swap" else plan.target_dish_id
    )
    if proof_dish and proof_dish not in source.options:
        return "stale_result_reference"
    return None


def plan_write(compiled_plan, context, facts) -> WriteDecision:
    """Map one fresh P3 plan to existing commerce args or terminal refusal."""
    if not isinstance(compiled_plan, CompileWouldMutate):
        return _reject("not_would_mutate")
    try:
        plan = validate_internal(CompileWouldMutate, compiled_plan)
    except Exception:  # noqa: BLE001 - corrupted plan fails closed
        return _reject("invalid_input")
    try:
        context = validate_internal(ImmutableTurnContext, context)
    except Exception:  # noqa: BLE001 - corrupted context fails closed
        return _reject("invalid_input")
    try:
        f = validate_internal(AuthoritativeFacts, facts)
    except Exception:  # noqa: BLE001 - invalid facts fail closed
        return _reject("invalid_input")

    if plan.operation == "clear_own":
        return _reject(
            "clear_own_not_enabled", plan.blocked_reason or "clear_own_not_enabled"
        )
    if plan.status != "hypothetical":
        return _reject("compile_blocked", plan.blocked_reason)
    if plan.origin is None:
        return _reject("invalid_origin")
    if not _origin_authority_matches(plan.origin, context.origin):
        return _reject("stale_scope")
    if (
        plan.origin.result_id is not None
        and plan.origin.result_id != context.origin.result_id
    ):
        return _reject("stale_result_reference")
    if (
        plan.origin.question_id is not None
        and plan.origin.question_id != context.origin.question_id
    ):
        return _reject("stale_scope")
    if not context.origin.request_key or not context.origin.payload_fingerprint:
        return _reject("insufficient_origin")
    scope_issue = _scope_issue(context, f, require_versions=True)
    if scope_issue is not None:
        return _reject(scope_issue)
    # A well-shaped typed plan is not authority. Require the actual canonical
    # server resolution retained in memory and the identical validated facts.
    # Recompute all literal, scope, target, quantity, budget and source-policy
    # decisions rather than trusting caller-provided arithmetic/preconditions.
    if plan.bound_resolution is None or plan.facts_fingerprint is None:
        return _reject("missing_compiled_proof")
    try:
        if _facts_fingerprint(f) != plan.facts_fingerprint:
            return _reject("stale_plan_facts")
        fresh = compile_plan(plan.bound_resolution, context, f)
        if not isinstance(fresh, CompileWouldMutate) or fresh.status != "hypothetical":
            return _reject("stale_plan_evidence")
        if fresh != plan:
            return _reject("stale_plan_evidence")
    except Exception:  # noqa: BLE001 - invalid proof cannot produce mapping
        return _reject("invalid_input")
    if f.closed:
        return _reject("closed_cart")
    if f.is_group and not f.is_member:
        return _reject("role_not_permitted")
    if plan.operation == "budget_change":
        if plan.budget_scope in (None, "unspecified"):
            return WriteClarify(
                reason="budget_scope_missing", required_field="budget_scope"
            )
        if plan.budget_amount is None:
            return WriteClarify(
                reason="budget_amount_missing", required_field="budget_amount"
            )
    preconditions_issue = _precondition_issue(plan)
    if preconditions_issue is not None:
        return _reject(preconditions_issue)
    shape_issue = _shape_issue(plan, f)
    if shape_issue is not None:
        return _reject(shape_issue)
    source_issue = _result_source_issue(plan, context)
    if source_issue is not None:
        return _reject(source_issue)

    parsed, cart_error = _validate_cart(f)
    if cart_error is not None:
        return _reject(cart_error)
    menu, lines, current_total = parsed
    preconditions = _preconditions(
        plan.preconditions, ("existing_commerce_revalidation",)
    )
    op = plan.operation

    if op == "budget_change":
        scope = plan.budget_scope
        if scope == "unspecified" or scope is None:
            return WriteClarify(
                reason="budget_scope_missing", required_field="budget_scope"
            )
        if plan.budget_amount is None:
            return WriteClarify(
                reason="budget_amount_missing", required_field="budget_amount"
            )
        if scope == "saved_profile":
            return _reject("saved_profile_requires_existing_route")
        if scope == "browse_filter" or scope not in ("order_hard_cap", "group_limit"):
            return _reject("invalid_budget_scope")
        if scope == "group_limit" and not f.is_group:
            return _reject("group_scope_missing")
        if not f.is_host:
            return _reject("role_not_permitted")
        if f.hard_cap is None and f.saved_budget is None and f.extra_budget is None:
            return _reject("insufficient_facts")
        amount = plan.budget_amount
        if plan.budget_change == "raise_by":
            if f.hard_cap is None:
                return _reject("stale_plan_arithmetic")
            expected = f.hard_cap + amount
        elif plan.budget_change == "lower_by":
            if f.hard_cap is None:
                return _reject("stale_plan_arithmetic")
            expected = f.hard_cap - amount
        elif plan.budget_change == "set":
            expected = amount
        else:
            return _reject("invalid_budget_change")
        if (
            expected != plan.resulting_budget_limit
            or expected < 0
            or expected > 1_000_000
            or plan.new_total != current_total
        ):
            return _reject("stale_plan_arithmetic")
        return WriteRequest(
            operation="limit",
            cart_id=f.cart,
            expected_revision=f.cart_revision,
            new_limit=expected,
            preconditions=preconditions,
        )

    target_line = None
    target_dish = None
    if op in ("set_total", "increment", "decrement", "multiply", "remove", "swap"):
        target_line = lines.get(plan.target_line_id)
        if target_line is None:
            return _reject("target_not_found")
        if plan.target_dish_id != target_line.dish_id:
            return _reject("target_dish_mismatch")
        if target_line.contributor != f.actor:
            return _reject("target_not_owned")
        target_dish = menu.get(target_line.dish_id)
        if target_dish is None:
            return _reject("target_not_found")

    if op == "add":
        dish_id = plan.target_dish_id
        if dish_id is None or dish_id not in menu:
            return _reject("target_not_found")
        target_dish = menu[dish_id]
        add_qty = plan.quantity if plan.quantity is not None else 1
        matching = [
            item
            for item in f.lines
            if item.contributor == f.actor
            and item.dish_id == dish_id
            and item.shared is False
        ]
        if len(matching) > 1:
            return _reject("ambiguous_commerce_lines")
        matching_line = matching[0] if matching else None
        if plan.target_line_id is not None and (
            matching_line is None
            or matching_line.line_id != plan.target_line_id
            or matching_line.shared
        ):
            return _reject("target_fact_mismatch")
        computed_qty = (
            matching_line.quantity if matching_line is not None else 0
        ) + add_qty
        if plan.resulting_quantity != computed_qty or computed_qty > 100:
            return _reject("invalid_plan_arithmetic")
        computed_total = current_total + target_dish.unit_price * add_qty
        if computed_total != plan.new_total:
            return _reject("invalid_plan_arithmetic")
        blockers = _basket_candidate_blockers(
            f,
            menu=menu,
            lines=lines,
            target_dish=target_dish,
            new_total=computed_total,
            context=context,
            frame=plan.source_frame,
        )
        if plan.origin_spend is not None and computed_total > plan.origin_spend:
            blockers.append("origin_spend_exceeded")
        if blockers:
            return _reject(blockers[0], blockers[0])
        if _cap_check(plan, f, computed_total) is not None:
            return _reject("policy_blocked")
        return WriteRequest(
            operation="add",
            cart_id=f.cart,
            expected_revision=f.cart_revision,
            dish_id=dish_id,
            quantity=add_qty,
            preconditions=preconditions,
        )

    if op == "swap":
        replacement = plan.replacement_dish_id
        if replacement is None or replacement not in menu:
            return _reject("target_not_found")
        replacement_dish = menu[replacement]
        result_qty = (
            plan.quantity if plan.quantity is not None else target_line.quantity
        )
        if not 1 <= result_qty <= 100:
            return _reject("quantity_out_of_range")
        if plan.resulting_quantity != result_qty:
            return _reject("invalid_plan_arithmetic")
        computed_total = (
            current_total
            - target_line.line_total
            + replacement_dish.unit_price * result_qty
        )
        if computed_total != plan.new_total:
            return _reject("invalid_plan_arithmetic")
        blockers = _basket_candidate_blockers(
            f,
            menu=menu,
            lines=lines,
            target_dish=replacement_dish,
            new_total=computed_total,
            context=context,
            frame=plan.source_frame,
            replacement_line=(target_line.line_id, replacement_dish),
        )
        if plan.origin_spend is not None and computed_total > plan.origin_spend:
            blockers.append("origin_spend_exceeded")
        if blockers:
            return _reject(blockers[0], blockers[0])
        if _cap_check(plan, f, computed_total) is not None:
            return _reject("policy_blocked")
        return WriteRequest(
            operation="swap",
            cart_id=f.cart,
            expected_revision=f.cart_revision,
            line_id=target_line.line_id,
            dish_id=replacement,
            quantity=result_qty,
            preconditions=preconditions,
        )

    if op in ("set_total", "increment", "decrement", "multiply"):
        if op == "set_total":
            computed_qty = plan.quantity
        elif op == "increment":
            computed_qty = target_line.quantity + plan.quantity
        elif op == "decrement":
            computed_qty = target_line.quantity - plan.quantity
        else:
            computed_qty = target_line.quantity * plan.factor
        if (
            computed_qty is None
            or computed_qty != plan.resulting_quantity
            or not 1 <= computed_qty <= 100
        ):
            return _reject("invalid_plan_arithmetic")
        computed_total = (
            current_total
            - target_line.line_total
            + target_dish.unit_price * computed_qty
        )
        if computed_total != plan.new_total:
            return _reject("invalid_plan_arithmetic")
        blockers = _basket_candidate_blockers(
            f,
            menu=menu,
            lines=lines,
            target_dish=target_dish,
            new_total=computed_total,
            context=context,
            frame=plan.source_frame,
        )
        if plan.origin_spend is not None and computed_total > plan.origin_spend:
            blockers.append("origin_spend_exceeded")
        if blockers:
            return _reject(blockers[0], blockers[0])
        if _cap_check(plan, f, computed_total) is not None:
            return _reject("policy_blocked")
        return WriteRequest(
            operation="set",
            cart_id=f.cart,
            expected_revision=f.cart_revision,
            line_id=target_line.line_id,
            quantity=computed_qty,
            preconditions=preconditions,
        )

    if op == "remove":
        computed_total = current_total - target_line.line_total
        if computed_total != plan.new_total or plan.resulting_quantity != 0:
            return _reject("invalid_plan_arithmetic")
        return WriteRequest(
            operation="remove",
            cart_id=f.cart,
            expected_revision=f.cart_revision,
            line_id=target_line.line_id,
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
    if type(is_group) is not bool or type(is_host) is not bool:
        return _reject("invalid_role")
    if is_group and not is_host:
        return _reject("role_not_permitted")
    if type(actor) is not str or type(scope_key) is not str:
        return _reject("invalid_handoff")
    if type(expected_profile_version) is not int or expected_profile_version < 0:
        return _reject("invalid_profile_version")
    if type(amount) is not int or amount < 0:
        return _reject("invalid_amount")
    try:
        return SavedBudgetHandoff(
            actor=actor,
            expected_profile_version=expected_profile_version,
            amount=amount,
            scope_key=scope_key,
            preconditions=(
                "sorted_cart_locks",
                "account_profile_guard",
                "current_policy",
            ),
        )
    except Exception:  # noqa: BLE001 - invalid handoff fails closed
        return _reject("invalid_handoff")
