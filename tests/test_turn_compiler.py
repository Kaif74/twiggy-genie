"""P3 pure compiler: inert plans, exact targets, quantity arithmetic and freshness."""

from __future__ import annotations

import ast
import copy
from pathlib import Path

import pytest
from pydantic import ValidationError

from genie import turn_compiler as tc
from genie.turn_context import build_turn_context
from tests.turn_p3_fixtures import (
    ack,
    clarify,
    dish,
    facts,
    line,
    mutate,
    read_plan,
    reject,
    result_context,
)

ROOT = Path(__file__).resolve().parents[1]


def compile_resolution(resolution, ctx_snapshot, fact_snapshot):
    context = build_turn_context(ctx_snapshot)
    facts_obj = tc.AuthoritativeFacts.model_validate(fact_snapshot)
    return tc.compile_plan(resolution, context, facts_obj)


def test_add_unique_result_is_inert_hypothetical_with_checked_arithmetic():
    ctx = result_context("D0505")
    f = facts(
        original_text="add two of it",
        lines=[],
        menu=[dish("D0505", price=92)],
        hard_cap=1000,
        saved_budget=500,
    )
    before_f = copy.deepcopy(f)
    before_ctx = copy.deepcopy(ctx)
    result = compile_resolution(
        mutate("add", target_dish_id="D0505", quantity=2, origin_result_id="rs-1",
               origin_generation=1, origin_cart_revision=2),
        ctx,
        f,
    )
    assert isinstance(result, tc.CompileWouldMutate)
    assert result.kind == "would_mutate"
    assert result.status == "hypothetical"
    assert result.operation == "add"
    assert result.target_dish_id == "D0505"
    assert result.quantity == 2
    assert result.resulting_quantity == 2
    assert result.new_total == 184
    assert result.reason == "action_ready"
    assert result.blocked_reason is None
    assert {"current_scope", "current_revision", "policy_checked",
            "atomic_receipt", "literal_evidence"} <= set(result.preconditions)
    assert f == before_f and ctx == before_ctx
    with pytest.raises(ValidationError):
        result.status = "ready"
    for forbidden in ("execute", "apply", "persist", "commit", "place_order"):
        assert not hasattr(result, forbidden)
    assert "approval_token" not in result.model_dump()


def test_owned_line_set_increment_decrement_multiply_remove_are_exact_and_inert():
    lines = [line("line-1", "D0505", quantity=1), line("line-2", "D0522", "Masala Dosa", 2, line_total=280)]
    menu = [dish("D0505", price=92), dish("D0522", "Masala Dosa", price=140)]
    for operation, extra, expected_qty, expected_total in (
        ("set_total", {"quantity": 3}, 3, 92 * 3 + 280),
        ("increment", {"quantity": 2}, 3, 92 * 3 + 280),
        ("multiply", {"factor": 4}, 4, 92 * 4 + 280),
        ("remove", {}, 0, 280),
    ):
        f = facts(
            original_text="change it by 2 3 4",
            lines=lines,
            menu=menu,
            hard_cap=1000,
            saved_budget=1000,
        )
        result = compile_resolution(
            mutate(operation, target_line_id="line-1", target_dish_id="D0505", **extra),
            result_context("D0505"),
            f,
        )
        assert isinstance(result, tc.CompileWouldMutate), (operation, result)
        assert result.status == "hypothetical", (operation, result)
        assert result.operation == operation
        assert result.target_line_id == "line-1"
        assert result.resulting_quantity == expected_qty
        assert result.new_total == expected_total
        assert result.status != "executed"

    decrement_zero = compile_resolution(
        mutate("decrement", target_line_id="line-1", target_dish_id="D0505", quantity=1),
        result_context("D0505"),
        facts(original_text="one less", lines=lines, menu=menu),
    )
    assert isinstance(decrement_zero, tc.CompileWouldMutate)
    assert decrement_zero.status == "blocked"
    assert decrement_zero.blocked_reason == "quantity_below_one"

    too_many = compile_resolution(
        mutate("multiply", target_line_id="line-2", target_dish_id="D0522", factor=60),
        result_context("D0505"),
        facts(original_text="multiply 60", lines=lines, menu=menu),
    )
    assert too_many.status == "blocked"
    assert too_many.blocked_reason == "quantity_out_of_range"


def test_swap_checks_replacement_availability_and_target_line_ownership():
    f = facts(
        original_text="swap line one with two masala dosa",
        lines=[line("line-1", "D0505")],
        menu=[dish("D0505"), dish("D0522", "Masala Dosa", price=140)],
        hard_cap=1000,
        saved_budget=1000,
    )
    result = compile_resolution(
        mutate(
            "swap",
            target_line_id="line-1",
            target_dish_id="D0505",
            replacement_dish_id="D0522",
            quantity=2,
        ),
        result_context("D0505"),
        f,
    )
    assert isinstance(result, tc.CompileWouldMutate)
    assert result.status == "hypothetical"
    assert result.target_line_id == "line-1"
    assert result.replacement_dish_id == "D0522"
    assert result.resulting_quantity == 2
    assert result.new_total == 280

    not_owned = compile_resolution(
        mutate("swap", target_line_id="line-1", target_dish_id="D0505", replacement_dish_id="D0522"),
        result_context("D0505"),
        facts(
            original_text="swap line one",
            lines=[line("line-1", "D0505", contributor="other")],
            menu=[dish("D0505"), dish("D0522", "Masala Dosa", price=140)],
            is_group=True,
            is_host=True,
        ),
    )
    assert not_owned.status == "blocked"
    assert not_owned.blocked_reason == "role_not_permitted"


def test_stale_or_foreign_result_and_scope_mismatch_never_compile():
    stale = compile_resolution(
        mutate("add", target_dish_id="D0505", quantity=1, origin_result_id="rs-old"),
        result_context("D0505"),
        facts(original_text="add it", menu=[dish("D0505")], saved_budget=500, hard_cap=1000),
    )
    assert isinstance(stale, tc.CompileReject)
    assert stale.reason == "stale_result_reference"

    expired_ctx = result_context("D0505")
    expired_ctx["state"]["result_set"]["expires"] = 999.0
    expired = compile_resolution(
        mutate("add", target_dish_id="D0505", quantity=1, origin_result_id="rs-1"),
        expired_ctx,
        facts(original_text="add it", menu=[dish("D0505")], saved_budget=500, hard_cap=1000),
    )
    assert isinstance(expired, tc.CompileReject)
    assert expired.reason == "stale_result_reference"

    scope = compile_resolution(
        mutate("add", target_dish_id="D0505", quantity=1),
        result_context("D0505"),
        facts(
            original_text="add it",
            menu=[dish("D0505")],
            generation=2,
            saved_budget=500,
            hard_cap=1000,
        ),
    )
    assert isinstance(scope, tc.CompileReject)
    assert scope.reason == "stale_scope"

    closed = compile_resolution(
        mutate("add", target_dish_id="D0505", quantity=1),
        result_context("D0505"),
        facts(
            original_text="add it",
            menu=[dish("D0505")],
            closed=True,
            saved_budget=500,
            hard_cap=1000,
        ),
    )
    assert isinstance(closed, tc.CompileReject)
    assert closed.reason == "closed_cart"


def test_target_missing_mismatch_closed_or_unavailable_is_blocked_or_rejected():
    missing = compile_resolution(
        mutate("add", target_dish_id="D0505", quantity=1),
        result_context("D0505"),
        facts(original_text="add it", menu=[dish("D0522")], saved_budget=500, hard_cap=1000),
    )
    assert isinstance(missing, tc.CompileReject)
    assert missing.reason == "target_not_found"

    mismatch = compile_resolution(
        mutate("set_total", target_line_id="line-1", target_dish_id="D0522", quantity=2),
        result_context("D0505"),
        facts(
            original_text="set it 2",
            lines=[line("line-1", "D0505")],
            menu=[dish("D0505"), dish("D0522")],
        ),
    )
    assert isinstance(mismatch, tc.CompileWouldMutate)
    assert mismatch.status == "blocked"
    assert mismatch.blocked_reason == "target_fact_mismatch"

    unavailable = compile_resolution(
        mutate("add", target_dish_id="D0505", quantity=1),
        result_context("D0505"),
        facts(
            original_text="add it",
            menu=[dish("D0505", available=False)],
            saved_budget=500,
            hard_cap=1000,
        ),
    )
    assert unavailable.status == "blocked"
    assert unavailable.blocked_reason == "catalog_unavailable"

    closed = compile_resolution(
        mutate("add", target_dish_id="D0505", quantity=1),
        result_context("D0505"),
        facts(
            original_text="add it",
            menu=[dish("D0505", open=False)],
            saved_budget=500,
            hard_cap=1000,
        ),
    )
    assert closed.status == "blocked"
    assert closed.blocked_reason == "restaurant_closed"


def test_non_mutating_resolutions_pass_through_as_typed_inert_decisions():
    ctx = build_turn_context(result_context())
    f = tc.AuthoritativeFacts.model_validate(facts())
    assert tc.compile_plan(read_plan(), ctx, f).kind == "read_plan"
    assert tc.compile_plan(ack(), ctx, f).kind == "noop"
    assert tc.compile_plan(clarify("budget_scope_missing", "budget_scope"), ctx, f).kind == "clarify"
    assert tc.compile_plan(reject("unsupported_action"), ctx, f).kind == "reject"
    assert tc.compile_plan({"not": "a resolution"}, ctx, f).kind == "reject"


def test_compiler_module_is_pure_offline_and_has_no_execution_surface(monkeypatch):
    allowed = {
        "__future__", "copy", "dataclasses", "hashlib", "math", "re",
        "typing", "unicodedata", "pydantic", "genie.turn_types",
        "genie.turn_context", "genie.state_resolver",
    }
    tree = ast.parse((ROOT / "genie" / "turn_compiler.py").read_text("utf8"))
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
    forbidden = {
        "socket", "httpx", "requests", "urllib", "sqlalchemy", "langgraph",
        "subprocess", "genie.db", "genie.commerce", "genie.browse",
        "genie.pending", "genie.agent", "genie.tools", "genie.app",
        "genie.catalog", "genie.money", "genie.intent", "genie.policy",
    }
    assert not (forbidden & set(imports))
    module_surface = {name: value for name, value in vars(tc).items() if callable(value)}
    assert "execute" not in module_surface
    assert "place_order" not in module_surface
