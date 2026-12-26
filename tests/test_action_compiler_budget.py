"""P3 budget scope, hard cap, effective budget and one-use allowance pure tests."""

from __future__ import annotations

import copy

from genie import turn_compiler as tc
from genie.turn_context import build_turn_context
from tests.turn_p3_fixtures import (
    dish,
    facts,
    line,
    mutate,
    result_context,
)


def compiled(resolution, ctx_snapshot, fact_snapshot):
    return tc.compile_plan(
        resolution,
        build_turn_context(ctx_snapshot),
        tc.AuthoritativeFacts.model_validate(fact_snapshot),
    )


def test_hard_cap_set_raise_and_lower_are_host_only_inert_arithmetic():
    ctx = result_context("D0505")
    for change, amount, current, expected in (
        ("set", 1000, 500, 1000),
        ("raise_by", 200, 500, 700),
        ("lower_by", 200, 500, 300),
    ):
        f = facts(
            original_text=f"change limit to {amount}",
            hard_cap=current,
            saved_budget=500,
            is_host=True,
        )
        result = compiled(
            mutate(
                "budget_change",
                budget_scope="order_hard_cap",
                budget_change=change,
                budget_amount=amount,
            ),
            ctx,
            f,
        )
        assert isinstance(result, tc.CompileWouldMutate), (change, result)
        assert result.status == "hypothetical"
        assert result.operation == "budget_change"
        assert result.budget_scope == "order_hard_cap"
        assert result.budget_change == change
        assert result.budget_amount == amount
        assert result.resulting_budget_limit == expected
        assert {"role_authority", "current_revision", "atomic_receipt"} <= set(
            result.preconditions
        )

    below_total = compiled(
        mutate(
            "budget_change",
            budget_scope="order_hard_cap",
            budget_change="set",
            budget_amount=50,
        ),
        ctx,
        facts(
            original_text="set limit 50",
            hard_cap=500,
            saved_budget=500,
            lines=[line("line-1", "D0505", quantity=1, line_total=92)],
            menu=[dish("D0505", price=92)],
        ),
    )
    assert below_total.status == "hypothetical"
    assert below_total.resulting_budget_limit == 50
    assert "existing_lines_preserved" in below_total.preconditions
    assert below_total.target_line_id is None

    overflow = compiled(
        mutate(
            "budget_change",
            budget_scope="order_hard_cap",
            budget_change="raise_by",
            budget_amount=2,
        ),
        ctx,
        facts(
            original_text="raise by 2",
            hard_cap=999_999,
            saved_budget=500,
        ),
    )
    assert overflow.status == "blocked"
    assert overflow.blocked_reason == "budget_amount_invalid"


def test_budget_saved_profile_scope_missing_amount_and_invalid_scope():
    ctx = result_context("D0505")
    saved = compiled(
        mutate(
            "budget_change",
            budget_scope="saved_profile",
            budget_change="set",
            budget_amount=1000,
        ),
        ctx,
        facts(original_text="change saved budget to 1000", hard_cap=500, saved_budget=500),
    )
    assert saved.status == "blocked"
    assert saved.blocked_reason == "saved_profile_requires_existing_route"

    missing_scope = compiled(
        mutate(
            "budget_change",
            budget_scope="unspecified",
            budget_change="set",
            budget_amount=1000,
        ),
        ctx,
        facts(original_text="change budget to 1000", hard_cap=500, saved_budget=500),
    )
    assert missing_scope.kind == "clarify"
    assert missing_scope.reason == "budget_scope_missing"
    assert missing_scope.required_field == "budget_scope"

    missing_amount = compiled(
        mutate(
            "budget_change",
            budget_scope="order_hard_cap",
            budget_change="set",
            budget_amount=None,
        ),
        ctx,
        facts(original_text="change limit", hard_cap=500, saved_budget=500),
    )
    assert missing_amount.kind == "clarify"
    assert missing_amount.reason == "budget_amount_missing"
    assert missing_amount.required_field == "budget_amount"

    browse_filter = compiled(
        mutate(
            "budget_change",
            budget_scope="browse_filter",
            budget_change="set",
            budget_amount=200,
        ),
        ctx,
        facts(original_text="raise it to 200", hard_cap=500, saved_budget=500),
    )
    assert browse_filter.kind == "reject"
    assert browse_filter.reason == "invalid_budget_scope"


def test_hard_cap_effective_budget_and_one_use_allowance_prevent_overspend():
    ctx = result_context("D0505")
    menu = [dish("D0505", price=92), dish("D0522", "Masala Dosa", price=140)]

    exact_cap = compiled(
        mutate("add", target_dish_id="D0505", quantity=2),
        ctx,
        facts(
            original_text="add two of it",
            lines=[],
            menu=menu,
            hard_cap=184,
            saved_budget=500,
        ),
    )
    assert exact_cap.status == "hypothetical"
    assert exact_cap.new_total == 184

    over_hard = compiled(
        mutate("add", target_dish_id="D0505", quantity=2),
        ctx,
        facts(
            original_text="add two of it",
            lines=[],
            menu=menu,
            hard_cap=119,
            saved_budget=500,
        ),
    )
    assert over_hard.status == "blocked"
    assert over_hard.blocked_reason == "hard_cap_exceeded"
    assert over_hard.new_total == 184

    over_saved = compiled(
        mutate("add", target_dish_id="D0522", quantity=1),
        ctx,
        facts(
            original_text="add it",
            lines=[],
            menu=menu,
            hard_cap=1000,
            saved_budget=120,
        ),
    )
    assert over_saved.status == "blocked"
    assert over_saved.blocked_reason == "effective_budget_exceeded"
    assert over_saved.new_total == 140

    one_use_not_capacity = compiled(
        mutate("add", target_dish_id="D0522", quantity=1),
        ctx,
        facts(
            original_text="add it",
            lines=[line("line-1", "D0505", line_total=92)],
            menu=menu,
            hard_cap=1000,
            saved_budget=300,
            extra_budget=1000,
        ),
    )
    assert one_use_not_capacity.status == "blocked"
    assert one_use_not_capacity.blocked_reason == "effective_budget_exceeded"
    assert one_use_not_capacity.new_total == 232

    # 92 + 92 = 184 > hard 119; the basket stays untouched and no partial add occurs.
    atomic = compiled(
        mutate("add", target_dish_id="D0505", quantity=1),
        ctx,
        facts(
            original_text="add one more",
            lines=[line("line-1", "D0505", quantity=1, line_total=92)],
            menu=menu,
            hard_cap=119,
            saved_budget=1000,
        ),
    )
    assert atomic.status == "blocked"
    assert atomic.blocked_reason == "hard_cap_exceeded"
    assert atomic.new_total == 184

    removed_free = compiled(
        mutate("remove", target_line_id="line-1", target_dish_id="D0505"),
        ctx,
        facts(
            original_text="remove it",
            lines=[line("line-1", "D0505", quantity=1, line_total=92)],
            menu=menu,
            hard_cap=50,
            saved_budget=50,
        ),
    )
    assert removed_free.status == "hypothetical"
    assert removed_free.new_total == 0
