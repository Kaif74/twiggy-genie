"""P7 pure natural-write plan to existing-commerce request mapping tests."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from genie import turn_actions as ta
from genie.turn_compiler import CompileWouldMutate

ROOT = Path(__file__).resolve().parents[1]


def facts(
    *,
    actor="u1",
    cart="u1",
    scope_key="scope-a",
    generation=1,
    chat_revision=5,
    cart_revision=2,
    is_group=False,
    is_host=True,
    lines=None,
    menu=None,
    hard_cap=1000,
    saved_budget=1000,
    extra_budget=None,
):
    from tests.turn_p3_fixtures import dish
    from tests.turn_p3_fixtures import facts as p3_facts

    return ta.AuthoritativeFacts.model_validate(
        p3_facts(
            actor=actor,
            cart=cart,
            scope_key=scope_key,
            generation=generation,
            chat_revision=chat_revision,
            cart_revision=cart_revision,
            is_group=is_group,
            is_host=is_host,
            original_text="add one 2 3 4 1000",
            lines=lines,
            menu=menu or [dish()],
            hard_cap=hard_cap,
            saved_budget=saved_budget,
            extra_budget=extra_budget,
        )
    )


def context(**overrides):
    from tests.turn_p2_fixtures import snapshot

    return ta.ImmutableTurnContext.model_validate(
        ta.build_turn_context(snapshot(**overrides))
    )


def plan(operation="add", **overrides):
    from tests.turn_p3_fixtures import default_origin

    base_preconditions = [
        "current_scope", "current_generation", "current_revision",
        "current_policy", "literal_evidence", "policy_checked", "atomic_receipt",
    ]
    extra = {
        "add": ["quantity_arithmetic", "budget_arithmetic"],
        "set_total": ["actor_ownership", "quantity_arithmetic", "budget_arithmetic"],
        "increment": ["actor_ownership", "quantity_arithmetic", "budget_arithmetic"],
        "decrement": ["actor_ownership", "quantity_arithmetic", "budget_arithmetic"],
        "multiply": ["actor_ownership", "quantity_arithmetic", "budget_arithmetic"],
        "swap": ["actor_ownership", "quantity_arithmetic", "budget_arithmetic"],
        "remove": ["actor_ownership", "quantity_arithmetic"],
        "budget_change": ["role_authority", "budget_arithmetic"],
    }.get(operation, [])
    value = {
        "reason": "action_ready",
        "status": "hypothetical",
        "operation": operation,
        "preconditions": tuple(base_preconditions + extra),
        "origin": default_origin(),
        "selected_evidence": ({
            "slot": "action", "role": "action", "quote": "add",
            "occurrence": 0, "value": "add",
        },),
    }
    if (
        operation == "budget_change"
        and overrides.get("status", "hypothetical") == "hypothetical"
    ):
        value["new_total"] = 0
    value.update(overrides)
    return CompileWouldMutate(**value)


def test_supported_actions_map_exactly_to_existing_commerce_arguments():
    from tests.turn_p3_fixtures import dish, line

    ctx = context()
    f = facts(
        lines=[line("line-1", "D0505", quantity=2, line_total=184)],
        menu=[dish("D0505", price=92), dish("D0522", "Masala Dosa", price=140)],
    )
    cases = [
        (
            plan("add", target_dish_id="D0505", quantity=1, resulting_quantity=3, new_total=276),
            {
                "operation": "add", "cart_id": "u1", "expected_revision": 2,
                "dish_id": "D0505", "quantity": 1,
            },
        ),
        (
            plan("set_total", target_line_id="line-1", target_dish_id="D0505",
                 quantity=3, resulting_quantity=3, new_total=276),
            {
                "operation": "set", "cart_id": "u1", "expected_revision": 2,
                "line_id": "line-1", "quantity": 3,
            },
        ),
        (
            plan("increment", target_line_id="line-1", target_dish_id="D0505",
                 quantity=2, resulting_quantity=4, new_total=368),
            {
                "operation": "set", "cart_id": "u1", "expected_revision": 2,
                "line_id": "line-1", "quantity": 4,
            },
        ),
        (
            plan("decrement", target_line_id="line-1", target_dish_id="D0505",
                 quantity=1, resulting_quantity=1, new_total=92),
            {
                "operation": "set", "cart_id": "u1", "expected_revision": 2,
                "line_id": "line-1", "quantity": 1,
            },
        ),
        (
            plan("multiply", target_line_id="line-1", target_dish_id="D0505",
                 factor=3, resulting_quantity=6, new_total=552),
            {
                "operation": "set", "cart_id": "u1", "expected_revision": 2,
                "line_id": "line-1", "quantity": 6,
            },
        ),
        (
            plan("remove", target_line_id="line-1", target_dish_id="D0505",
                 resulting_quantity=0, new_total=0),
            {
                "operation": "remove", "cart_id": "u1", "expected_revision": 2,
                "line_id": "line-1",
            },
        ),
        (
            plan("swap", target_line_id="line-1", target_dish_id="D0505",
                 replacement_dish_id="D0522", quantity=1, resulting_quantity=1,
                 new_total=140),
            {
                "operation": "swap", "cart_id": "u1", "expected_revision": 2,
                "line_id": "line-1", "dish_id": "D0522", "quantity": 1,
            },
        ),
        (
            plan("budget_change", budget_scope="order_hard_cap",
                 budget_change="set", budget_amount=1000,
                 resulting_budget_limit=1000, new_total=184),
            {
                "operation": "limit", "cart_id": "u1", "expected_revision": 2,
                "new_limit": 1000,
            },
        ),
    ]
    for compiled_plan, expected_args in cases:
        result = ta.plan_write(compiled_plan, ctx, f)
        assert isinstance(result, ta.WriteRequest), (compiled_plan.operation, result)
        assert result.kind == "write_request"
        assert result.operation == expected_args["operation"]
        assert result.atomic is True
        assert result.requires_receipt is True
        assert result.preconditions and "existing_commerce_revalidation" in result.preconditions
        assert result.commerce_args() == expected_args
        assert "approval_token" not in result.model_dump()
        assert "confirmation_id" not in result.model_dump()
        for forbidden in ("execute", "apply", "commit", "place_order", "call_tool"):
            assert not hasattr(result, forbidden)
        with pytest.raises(ValidationError):
            result.operation = "add"


def test_write_plan_verifies_fresh_revision_scope_arithmetic_and_line_ownership():
    from tests.turn_p3_fixtures import line

    ctx = context()
    f = facts(lines=[line("line-1", "D0505", quantity=2, line_total=184)])
    plan_add = plan("add", target_dish_id="D0505", quantity=1, resulting_quantity=3, new_total=276)

    stale = ta.plan_write(
        plan_add,
        ctx,
        facts(cart_revision=3, lines=[line("line-1", "D0505", quantity=2, line_total=184)]),
    )
    assert isinstance(stale, ta.WriteReject)
    assert stale.reason == "stale_scope"

    wrong_scope = ta.plan_write(
        plan_add,
        ctx,
        facts(actor="u2", lines=[line("line-1", "D0505", quantity=2, line_total=184)]),
    )
    assert wrong_scope.kind == "reject"

    bad_arithmetic = ta.plan_write(
        plan("set_total", target_line_id="line-1", target_dish_id="D0505",
             quantity=3, resulting_quantity=9, new_total=276),
        ctx,
        f,
    )
    assert isinstance(bad_arithmetic, ta.WriteReject)
    assert bad_arithmetic.reason == "invalid_plan_arithmetic"

    other_line = ta.plan_write(
        plan("set_total", target_line_id="line-1", target_dish_id="D0505",
             quantity=3, resulting_quantity=3, new_total=276),
        ctx,
        facts(lines=[line("line-1", "D0505", quantity=2, line_total=184, contributor="other")]),
    )
    assert isinstance(other_line, ta.WriteReject)
    assert other_line.reason == "target_not_owned"

    missing_line = ta.plan_write(
        plan("remove", target_line_id="line-9", target_dish_id="D0505",
             resulting_quantity=0, new_total=0),
        ctx,
        f,
    )
    assert missing_line.kind == "reject"


def test_blocked_and_unsupported_plans_never_produce_write_requests():
    ctx = context()
    f = facts()
    for blocked in (
        plan("add", target_dish_id="D0505", quantity=2, resulting_quantity=2,
             new_total=184, status="blocked", blocked_reason="hard_cap_exceeded"),
        plan("add", target_dish_id="D0505", quantity=2, resulting_quantity=2,
             new_total=184, status="blocked", blocked_reason="food_policy_conflict_allergen"),
        plan("budget_change", budget_scope="saved_profile", budget_change="set",
             budget_amount=1000, resulting_budget_limit=1000, status="blocked",
             blocked_reason="saved_profile_requires_existing_route"),
        plan("clear_own", status="blocked", blocked_reason="clear_own_not_enabled"),
    ):
        result = ta.plan_write(blocked, ctx, f)
        assert isinstance(result, ta.WriteReject)
        assert result.kind == "reject"
        assert result.blocked_reason == blocked.blocked_reason
        assert not hasattr(result, "commerce_args")

    not_plan = ta.plan_write({"kind": "clarify"}, ctx, f)
    assert isinstance(not_plan, ta.WriteReject)
    assert not_plan.reason == "not_would_mutate"

    unspecified = ta.plan_write(
        plan("budget_change", budget_scope="unspecified", budget_change="set",
             budget_amount=1000),
        ctx,
        f,
    )
    assert isinstance(unspecified, ta.WriteClarify)
    assert unspecified.reason == "budget_scope_missing"
    assert unspecified.required_field == "budget_scope"

    missing_amount = ta.plan_write(
        plan("budget_change", budget_scope="order_hard_cap", budget_change="set"),
        ctx,
        f,
    )
    assert isinstance(missing_amount, ta.WriteClarify)
    assert missing_amount.reason == "budget_amount_missing"


def test_group_host_limit_and_nonhost_guest_are_enforced_at_execution_request():
    ctx = context(state={})
    base = facts(is_group=True, is_host=True, hard_cap=1000, saved_budget=500)
    allowed = ta.plan_write(
        plan("budget_change", budget_scope="group_limit", budget_change="set",
             budget_amount=1200, resulting_budget_limit=1200, new_total=0),
        ctx,
        base,
    )
    assert isinstance(allowed, ta.WriteRequest)
    assert allowed.commerce_args() == {
        "operation": "limit", "cart_id": "u1", "expected_revision": 2,
        "new_limit": 1200,
    }

    guest = ta.plan_write(
        plan("budget_change", budget_scope="group_limit", budget_change="set",
             budget_amount=1200, resulting_budget_limit=1200),
        ctx,
        facts(is_group=True, is_host=False, hard_cap=1000, saved_budget=500),
    )
    assert isinstance(guest, ta.WriteReject)
    assert guest.reason == "role_not_permitted"

    personal_group_scope = ta.plan_write(
        plan("budget_change", budget_scope="group_limit", budget_change="set",
             budget_amount=1200, resulting_budget_limit=1200),
        ctx,
        facts(is_group=False, is_host=True, hard_cap=1000, saved_budget=500),
    )
    assert isinstance(personal_group_scope, ta.WriteReject)
    assert personal_group_scope.reason == "group_scope_missing"


def test_saved_budget_handoff_is_inert_account_guarded_and_never_unsafe_chat_setter():
    handoff = ta.build_saved_budget_handoff(
        actor="u1", expected_profile_version=4, amount=1000,
        scope_key="scope-a", is_group=False, is_host=True,
    )
    assert isinstance(handoff, ta.SavedBudgetHandoff)
    assert handoff.kind == "saved_budget_handoff"
    assert handoff.amount == 1000
    assert handoff.expected_profile_version == 4
    assert "sorted_cart_locks" in handoff.preconditions
    assert "account_profile_guard" in handoff.preconditions
    assert handoff.executed is False
    assert "approval_token" not in handoff.model_dump()
    for forbidden in ("execute", "apply", "write", "commit"):
        assert not hasattr(handoff, forbidden)

    with pytest.raises(ValidationError):
        ta.SavedBudgetHandoff(
            actor="u1", expected_profile_version=4, amount=1000,
            scope_key="scope-a", preconditions=("sorted_cart_locks",),
            executed=True,
        )
    guest = ta.build_saved_budget_handoff(
        actor="u1", expected_profile_version=4, amount=1000,
        scope_key="scope-a", is_group=True, is_host=False,
    )
    assert guest.kind == "reject"
    assert guest.reason == "role_not_permitted"


def test_actions_module_is_pure_and_has_no_network_or_execution_surface():
    allowed = {
        "__future__", "copy", "re", "typing", "pydantic",
        "genie.turn_types", "genie.turn_context", "genie.turn_compiler",
    }
    tree = ast.parse((ROOT / "genie" / "turn_actions.py").read_text("utf8"))
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if getattr(node, "level", 0):
                module = "genie." + module
            imports.append(module)
    assert set(imports) <= allowed
    assert not ({
        "socket", "httpx", "requests", "urllib", "sqlalchemy", "langgraph",
        "subprocess", "genie.db", "genie.commerce", "genie.agent", "genie.tools",
        "genie.app", "genie.pending", "genie.browse",
    } & set(imports))
    for name in ("execute", "commit", "place_order", "call_tool"):
        assert not hasattr(ta, name)
