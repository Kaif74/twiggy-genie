"""Pure P3 compilation using canonical admitted turn evidence."""

import ast
import copy
from pathlib import Path

import pytest
from pydantic import ValidationError

from genie import turn_compiler as tc
from tests import turn_p2_fixtures as p
from tests import turn_p3_fixtures as f

ROOT = Path(__file__).resolve().parents[1]
MENU = [f.dish(), f.dish("D0522", "Masala Dosa", price=140)]


def denied(result):
    return not (
        isinstance(result, tc.CompileWouldMutate) and result.status == "hypothetical"
    )


def test_add_unique_result_is_inert_hypothetical_with_checked_arithmetic():
    fs = f.facts()
    ctx = f.result_context()
    before = copy.deepcopy((ctx, fs))
    result, _, _ = f.actual(
        "add 2 of it",
        f.add_exact("add 2 of it", qty=2),
        fact_snapshot=fs,
        ctx_snapshot=ctx,
    )
    assert not denied(result)
    assert (
        result.target_dish_id,
        result.quantity,
        result.resulting_quantity,
        result.new_total,
    ) == ("D0505", 2, 2, 184)
    assert {
        "current_scope",
        "current_revision",
        "policy_checked",
        "atomic_receipt",
        "literal_evidence",
    } <= set(result.preconditions)
    assert (ctx, fs) == before
    with pytest.raises(ValidationError):
        result.status = "ready"
    assert "approval_token" not in result.model_dump()
    assert "bound_resolution" not in result.model_dump()
    for name in ("execute", "apply", "persist", "commit", "place_order"):
        assert not hasattr(result, name)


@pytest.mark.parametrize(
    "operation,text,amount,qty,total",
    [
        ("set_total", "make Vada Pav 3", 3, 3, 556),
        ("increment", "increase Vada Pav by 2", 2, 3, 556),
        ("multiply", "multiply Vada Pav by 4", 4, 4, 648),
        ("remove", "remove Vada Pav", None, 0, 280),
    ],
)
def test_owned_line_set_increment_decrement_multiply_remove_are_exact_and_inert(
    operation, text, amount, qty, total
):
    fs = f.facts(
        lines=[f.line(), f.line("line-2", "D0522", "Masala Dosa", 2, line_total=280)],
        menu=MENU,
        saved_budget=1000,
    )
    result, _, _ = f.actual(
        text, f.line_act(operation, text, amount=amount), fact_snapshot=fs
    )
    assert not denied(result), result
    assert (
        result.operation,
        result.target_line_id,
        result.resulting_quantity,
        result.new_total,
    ) == (operation, "line-1", qty, total)
    # Explicit zero / overflow requests must never silently delete or truncate.
    for command, op, n in (
        ("reduce Vada Pav by 1", "decrement", 1),
        ("multiply Masala Dosa by 60", "multiply", 60),
    ):
        # Factor 60 exceeds the contract bound; model may instead propose a smaller value, still no write.
        a = f.line_act(
            op,
            command,
            amount=min(n, 20),
            name="Masala Dosa" if n == 60 else "Vada Pav",
        )
        result, _, _ = f.actual(command, a, fact_snapshot=fs)
        assert denied(result)


def test_swap_checks_replacement_availability_and_target_line_ownership():
    text = "swap Vada Pav for Masala Dosa"
    act = f.line_act("swap", text, replacement="Masala Dosa")
    fs = f.facts(
        lines=[f.line(quantity=2, line_total=184)], menu=MENU, saved_budget=1000
    )
    result, ctx, _ = f.actual(text, act, fact_snapshot=fs)
    assert not denied(result), result
    assert (
        result.target_line_id,
        result.replacement_dish_id,
        result.resulting_quantity,
        result.new_total,
    ) == ("line-1", "D0522", 2, 280)
    resolution = result.bound_resolution
    for modified in (
        {**fs, "lines": [f.line(quantity=2, line_total=184, contributor="other")]},
        {**fs, "menu": [MENU[0], {**MENU[1], "available": False}]},
    ):
        assert denied(
            tc.compile_plan(resolution, ctx, {**modified, "original_text": text})
        )


def test_stale_or_foreign_result_and_scope_mismatch_never_compile():
    plan, ctx, fs = f.actual("add it", f.add_exact())
    assert not denied(plan)
    for key, val in (
        ("generation", 2),
        ("actor", "other"),
        ("cart_revision", 4),
        ("closed", True),
    ):
        assert denied(
            tc.compile_plan(
                plan.bound_resolution, ctx, fs.model_copy(update={key: val})
            )
        )
    expired = f.result_context()
    expired["state"]["result_set"]["expires"] = 999
    assert denied(f.actual("add it", f.add_exact(), ctx_snapshot=expired)[0])
    forged = plan.bound_resolution.model_copy(
        update={"origin": ctx.origin.model_copy(update={"result_id": "stale"})}
    )
    assert denied(tc.compile_plan(forged, ctx, fs))


@pytest.mark.parametrize(
    "changes",
    [
        {"menu": [f.dish("D0522")]},
        {"menu": [f.dish(available=False)]},
        {"menu": [f.dish(open=False)]},
        {"menu": [f.dish(city="Mumbai")]},
    ],
)
def test_target_missing_mismatch_closed_or_unavailable_is_blocked_or_rejected(changes):
    result, _, _ = f.actual(
        "add it",
        f.add_exact(),
        fact_snapshot=f.facts(**changes),
        ctx_snapshot=f.result_context(),
    )
    assert denied(result)


def test_non_mutating_resolutions_pass_through_as_typed_inert_decisions():
    for text, act, kind in (
        ("show Vada Pav", p.browse_act(p.named_subject("Vada Pav")), "read_plan"),
        ("hi", p.greeting(), "noop"),
        (
            "change budget to 1000",
            p.budget_act(quote="change budget to 1000", amount=1000),
            "clarify",
        ),
    ):
        assert f.actual(text, act)[0].kind == kind
    ctx = f.actual("add it", f.add_exact())[1]
    for fabricated in (
        f.read_plan(),
        f.ack(),
        f.clarify(),
        f.reject(),
        {"not": "resolution"},
    ):
        assert tc.compile_plan(fabricated, ctx, f.facts()).kind == "reject"


def test_compiler_module_is_pure_offline_and_has_no_execution_surface(monkeypatch):
    # The compiler shares the existing pure deterministic parsers, never their
    # callers (commerce, DB, graph, provider or tools).
    allowed = {
        "__future__",
        "copy",
        "dataclasses",
        "hashlib",
        "json",
        "math",
        "re",
        "typing",
        "unicodedata",
        "pydantic",
        "genie",
        "genie.turn_types",
        "genie.turn_context",
        "genie.state_resolver",
        "genie.money",
        "genie.duration",
        "genie.cart_actions",
    }

    def imports(path):
        result = set()
        for node in ast.walk(ast.parse(path.read_text("utf8"))):
            if isinstance(node, ast.Import):
                result.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                result.add(("genie." if node.level else "") + (node.module or ""))
        return result

    assert imports(ROOT / "genie" / "turn_compiler.py") <= allowed
    forbidden = {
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
        "genie.catalog",
        "genie.intent",
        "genie.policy",
    }
    for module in ("cart_actions", "money", "duration"):
        assert not forbidden & imports(ROOT / "genie" / f"{module}.py")
    assert not hasattr(tc, "execute") and not hasattr(tc, "place_order")
