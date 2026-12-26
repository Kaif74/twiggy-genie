"""P7 pure natural-write plan to existing-commerce request mapping tests."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from genie import turn_actions as ta
from genie.turn_compiler import CompileWouldMutate

ROOT = Path(__file__).resolve().parents[1]


from tests import turn_p2_fixtures as p
from tests import turn_p3_fixtures as f


def actual(text, act, **changes):
    return f.actual(text, act, fact_snapshot=f.facts(**changes))


@pytest.mark.parametrize(
    "command,kind,amount,expected",
    [
        (
            "add 1 D0505",
            "add",
            1,
            {"operation": "add", "dish_id": "D0505", "quantity": 1},
        ),
        (
            "make Vada Pav 3",
            "set_total",
            3,
            {"operation": "set", "line_id": "line-1", "quantity": 3},
        ),
        (
            "increase Vada Pav by 2",
            "increment",
            2,
            {"operation": "set", "line_id": "line-1", "quantity": 4},
        ),
        (
            "reduce Vada Pav by 1",
            "decrement",
            1,
            {"operation": "set", "line_id": "line-1", "quantity": 1},
        ),
        (
            "multiply Vada Pav by 3",
            "multiply",
            3,
            {"operation": "set", "line_id": "line-1", "quantity": 6},
        ),
        (
            "remove Vada Pav",
            "remove",
            None,
            {"operation": "remove", "line_id": "line-1"},
        ),
        (
            "swap Vada Pav for Masala Dosa",
            "swap",
            None,
            {
                "operation": "swap",
                "line_id": "line-1",
                "dish_id": "D0522",
                "quantity": 2,
            },
        ),
        (
            "set order limit to 1000",
            "budget_change",
            1000,
            {"operation": "limit", "new_limit": 1000},
        ),
    ],
)
def test_supported_actions_map_exactly_to_existing_commerce_arguments(
    command, kind, amount, expected
):
    if kind == "add":
        act = f.add_exact(command, dish_id="D0505", qty=amount)
    elif kind == "budget_change":
        act = p.budget_act("order_hard_cap", "set", amount, command)
    else:
        act = f.line_act(kind, command, amount=amount, replacement="Masala Dosa")
    plan, ctx, fs = actual(
        command,
        act,
        lines=[f.line(quantity=2, line_total=184)],
        menu=[f.dish(), f.dish("D0522", "Masala Dosa", price=140)],
        saved_budget=1000,
    )
    result = ta.plan_write(plan, ctx, fs)
    assert isinstance(result, ta.WriteRequest), (plan, result)
    assert result.commerce_args() == {
        "cart_id": "u1",
        "expected_revision": 2,
        **expected,
    }
    assert result.atomic and result.requires_receipt
    assert "existing_commerce_revalidation" in result.preconditions
    assert not {"approval_token", "confirmation_id"} & set(result.model_dump())
    for name in ("execute", "apply", "commit", "place_order", "call_tool"):
        assert not hasattr(result, name)
    with pytest.raises(ValidationError):
        result.operation = "add"


def test_write_plan_verifies_fresh_revision_scope_arithmetic_and_line_ownership():
    plan, ctx, fs = actual(
        "add 1 D0505",
        f.add_exact("add 1 D0505", dish_id="D0505", qty=1),
        lines=[f.line(quantity=2, line_total=184)],
    )
    assert isinstance(ta.plan_write(plan, ctx, fs), ta.WriteRequest)
    for modified in (
        fs.model_copy(update={"cart_revision": 3}),
        fs.model_copy(update={"actor": "u2"}),
        fs.model_copy(update={"lines": ()}),
        fs.model_copy(
            update={"lines": (fs.lines[0].model_copy(update={"contributor": "other"}),)}
        ),
    ):
        assert isinstance(ta.plan_write(plan, ctx, modified), ta.WriteReject)
    for forged in (
        plan.model_copy(update={"resulting_quantity": 9}),
        plan.model_copy(update={"target_line_id": "line-9"}),
        plan.model_copy(update={"bound_resolution": None}),
        plan.model_copy(update={"facts_fingerprint": None}),
    ):
        assert isinstance(ta.plan_write(forged, ctx, fs), ta.WriteReject)


def test_blocked_and_unsupported_plans_never_produce_write_requests():
    cases = [
        actual("add it", f.add_exact(), hard_cap=50),
        actual(
            "add it",
            f.add_exact(),
            rules={"allergens": ["peanut"]},
            menu=[f.dish(allergens=["peanut"])],
        ),
        actual(
            "change saved budget to 1000",
            p.budget_act("saved_profile", "set", 1000, "change saved budget to 1000"),
        ),
        actual("clear my cart", p.clear_own_act(), lines=[f.line()]),
        actual(
            "change budget to 1000",
            p.budget_act("unspecified", "set", 1000, "change budget to 1000"),
        ),
        actual(
            "set order limit",
            p.budget_act("order_hard_cap", "set", None, "set order limit"),
        ),
    ]
    for plan, ctx, fs in cases:
        result = ta.plan_write(plan, ctx, fs)
        assert isinstance(result, ta.WriteReject), (plan, result)
        assert not hasattr(result, "commerce_args")
        if isinstance(plan, CompileWouldMutate):
            assert result.blocked_reason == plan.blocked_reason
    assert (
        ta.plan_write({"kind": "clarify"}, cases[0][1], cases[0][2]).reason
        == "not_would_mutate"
    )


def test_group_host_limit_and_nonhost_guest_are_enforced_at_execution_request():
    text = "set group limit 1200"
    act = p.budget_act("group_limit", "set", 1200, text)
    plan, ctx, fs = actual(text, act, is_group=True, is_host=True)
    allowed = ta.plan_write(plan, ctx, fs)
    assert isinstance(allowed, ta.WriteRequest), allowed
    assert allowed.commerce_args() == {
        "operation": "limit",
        "cart_id": "u1",
        "expected_revision": 2,
        "new_limit": 1200,
    }
    for modified in (
        fs.model_copy(update={"is_host": False}),
        fs.model_copy(update={"is_group": False}),
    ):
        result = ta.plan_write(plan, ctx, modified)
        assert isinstance(result, ta.WriteReject)


def test_saved_budget_handoff_is_inert_account_guarded_and_never_unsafe_chat_setter():
    handoff = ta.build_saved_budget_handoff(
        actor="u1",
        expected_profile_version=4,
        amount=1000,
        scope_key="scope-a",
        is_group=False,
        is_host=True,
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
            actor="u1",
            expected_profile_version=4,
            amount=1000,
            scope_key="scope-a",
            preconditions=("sorted_cart_locks",),
            executed=True,
        )
    guest = ta.build_saved_budget_handoff(
        actor="u1",
        expected_profile_version=4,
        amount=1000,
        scope_key="scope-a",
        is_group=True,
        is_host=False,
    )
    assert guest.kind == "reject"
    assert guest.reason == "role_not_permitted"


def test_actions_module_is_pure_and_has_no_network_or_execution_surface():
    allowed = {
        "__future__",
        "copy",
        "re",
        "typing",
        "pydantic",
        "genie.turn_types",
        "genie.turn_context",
        "genie.turn_compiler",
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
    assert not (
        {
            "socket",
            "httpx",
            "requests",
            "urllib",
            "sqlalchemy",
            "langgraph",
            "subprocess",
            "genie.db",
            "genie.commerce",
            "genie.agent",
            "genie.tools",
            "genie.app",
            "genie.pending",
            "genie.browse",
        }
        & set(imports)
    )
    for name in ("execute", "commit", "place_order", "call_tool"):
        assert not hasattr(ta, name)
