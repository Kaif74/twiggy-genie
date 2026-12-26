"""Literal, admitted budget arithmetic, with existing cart/allowance policy."""

import pytest

from genie import turn_compiler as tc
from tests import turn_p2_fixtures as p
from tests import turn_p3_fixtures as f


def compiled(text, act, **facts):
    return f.actual(text, act, fact_snapshot=f.facts(**facts))[0]


@pytest.mark.parametrize(
    "change,text,amount,current,expected",
    [
        ("set", "set order limit to 1000", 1000, 500, 1000),
        ("raise_by", "raise order limit by 200", 200, 500, 700),
        ("lower_by", "lower order limit by 200", 200, 500, 300),
    ],
)
def test_hard_cap_set_raise_and_lower_are_host_only_inert_arithmetic(
    change, text, amount, current, expected
):
    result = compiled(
        text, p.budget_act("order_hard_cap", change, amount, text), hard_cap=current
    )
    assert (
        isinstance(result, tc.CompileWouldMutate) and result.status == "hypothetical"
    ), result
    assert (
        result.budget_scope,
        result.budget_change,
        result.budget_amount,
        result.resulting_budget_limit,
    ) == ("order_hard_cap", change, amount, expected)
    assert {"role_authority", "current_revision", "atomic_receipt"} <= set(
        result.preconditions
    )
    below = compiled(
        "set limit 50",
        p.budget_act("order_hard_cap", "set", 50, "set limit 50"),
        lines=[f.line()],
    )
    assert (
        below.status == "hypothetical"
        and below.resulting_budget_limit == 50
        and below.new_total == 92
    )
    assert "existing_lines_preserved" in below.preconditions
    overflow = compiled(
        "raise order limit by 2",
        p.budget_act("order_hard_cap", "raise_by", 2, "raise order limit by 2"),
        hard_cap=999999,
    )
    assert (
        overflow.status == "blocked"
        and overflow.blocked_reason == "budget_amount_invalid"
    )


def test_budget_saved_profile_scope_missing_amount_and_invalid_scope():
    cases = [
        ("change saved budget to 1000", "saved_profile", 1000),
        ("change budget to 1000", "unspecified", 1000),
        ("set order limit", "order_hard_cap", None),
        ("set browse limit to 200", "browse_filter", 200),
    ]
    results = [compiled(t, p.budget_act(s, "set", a, t)) for t, s, a in cases]
    assert all(
        not isinstance(r, tc.CompileWouldMutate) or r.status == "blocked"
        for r in results
    ), results
    assert results[0].blocked_reason == "saved_profile_requires_existing_route"
    assert results[1].kind == "clarify" and results[1].required_field == "budget_scope"
    assert results[2].kind == "clarify" and results[2].required_field == "budget_amount"


def test_hard_cap_effective_budget_and_one_use_allowance_prevent_overspend():
    menu = [f.dish(), f.dish("D0522", "Masala Dosa", price=140)]
    for command, sku, count, cap, saved, extra, lines, status, reason, total in (
        ("add 2 D0505", "D0505", 2, 184, 500, None, [], "hypothetical", None, 184),
        (
            "add 2 D0505",
            "D0505",
            2,
            119,
            500,
            None,
            [],
            "blocked",
            "hard_cap_exceeded",
            184,
        ),
        (
            "add D0522",
            "D0522",
            None,
            1000,
            120,
            None,
            [],
            "blocked",
            "effective_budget_exceeded",
            140,
        ),
        (
            "add 2 D0522",
            "D0522",
            2,
            1000,
            300,
            1000,
            [f.line()],
            "blocked",
            "effective_budget_exceeded",
            372,
        ),
        (
            "add 1 more Vada Pav",
            "D0505",
            1,
            119,
            1000,
            None,
            [f.line()],
            "blocked",
            "hard_cap_exceeded",
            184,
        ),
    ):
        act = f.add_exact(command, dish_id=sku, qty=count)
        if "more" in command:
            act = p.add_act(
                p.target_named_line("Vada Pav", quote="Vada Pav"),
                count=1,
                quote=command,
            )
        result = compiled(
            command,
            act,
            lines=lines,
            menu=menu,
            hard_cap=cap,
            saved_budget=saved,
            extra_budget=extra,
        )
        assert isinstance(result, tc.CompileWouldMutate), result
        assert (result.status, result.blocked_reason, result.new_total) == (
            status,
            reason,
            total,
        ), result
    removed = compiled(
        "remove Vada Pav",
        f.line_act("remove", "remove Vada Pav"),
        lines=[f.line()],
        hard_cap=50,
        saved_budget=50,
    )
    assert removed.status == "hypothetical" and removed.new_total == 0
