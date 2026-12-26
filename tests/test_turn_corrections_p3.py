"""Consolidated P3 compiler correction regressions and positive controls."""

from __future__ import annotations

import pytest

from genie import state_resolver as sr
from genie import turn_compiler as cp
from genie import turn_context as tc
from tests import turn_p2_fixtures as p
from tests import turn_p3_fixtures as f


def context(**kw):
    return tc.build_turn_context(p.snapshot(**kw))


def resolve(a, c, text):
    return sr.resolve_state(p.proposal(a), c, text)


def request(text="add one Vada Pav", ordinal=1):
    c = context(
        state={"result_set": p.two_card_result()},
        visible_cards=p.two_cards(),
    )
    target = (
        p.target_named_dish("Vada Pav", quote="Vada Pav")
        if text == "add one Vada Pav" and ordinal == 1
        else p.target_ordinal(ordinal, quote=text)
    )
    a = p.add_act(target, quote=text)
    r = resolve(a, c, text)
    facts = f.facts(
        original_text=text,
        menu=[f.dish(), f.dish("D0522", "Masala Dosa", price=140)],
    )
    return c, r, facts


def refused(plan):
    assert plan.kind in ("clarify", "reject") or (
        plan.kind == "would_mutate" and plan.status == "blocked"
    ), plan


def test_positive_named_add_compiles_with_checked_arithmetic():
    c, r, fs = request()
    plan = cp.compile_plan(r, c, fs)
    assert plan.kind == "would_mutate"
    assert plan.status == "hypothetical"
    assert plan.operation == "add"
    assert plan.target_dish_id == "D0505"
    assert plan.new_total == 92
    assert plan.origin == c.origin
    assert plan.selected_evidence


@pytest.mark.parametrize(
    "text,ordinal",
    [
        ("do nothing yet", 1),
        ("Show me Vada Pav options", 1),
        ("Vada Pav mat add karna", 1),
        ("add one Vada Pav", 2),
        ("add first", 2),
        ("add -1 Vada Pav", 1),
        ("add 1.5 Vada Pav", 1),
        ("add 9 Vada Pav", 1),
    ],
)
def test_literal_action_polarity_target_ordinal_and_quantity_semantics(text, ordinal):
    c, r, fs = request(text, ordinal)
    refused(cp.compile_plan(r, c, fs))


def test_money_role_cannot_become_quantity():
    text = "add Vada Pav for ₹2"
    c, _, fs = request(text)
    r = resolve(
        p.add_act(
            p.target_named_dish("Vada Pav", quote="Vada Pav"),
            quote=text,
            count=2,
        ),
        c,
        text,
    )
    refused(cp.compile_plan(r, c, fs))


def test_corrective_removal_is_allowed_despite_old_line_allergen():
    c = context(own_lines=[p.own_line()])
    r = resolve(p.remove_act(p.target_single_line(quote="it")), c, "remove it")
    fs = f.facts(
        original_text="remove it",
        lines=[f.line()],
        menu=[f.dish(allergens=["peanut"])],
        rules={"allergens": ["peanut"]},
    )
    plan = cp.compile_plan(r, c, fs)
    assert plan.kind == "would_mutate"
    assert plan.status == "hypothetical"
    assert plan.operation == "remove"
    assert plan.new_total == 0
    assert plan.resulting_quantity == 0


def test_blocked_plan_stays_blocked():
    c, _, fs = request()
    plan = cp.compile_plan(
        f.mutate(
            target_dish_id="D0505",
            status="blocked",
            blocked_reason="clear_own_not_enabled",
        ),
        c,
        fs,
    )
    refused(plan)
    assert plan.kind == "reject" and plan.reason == "invalid_origin"
    # Genuine policy-blocked plans retain their blocker.
    c, r, fs = request()
    plan = cp.compile_plan(r, c, {**fs, "hard_cap": 50})
    assert plan.status == "blocked" and plan.blocked_reason == "hard_cap_exceeded"


@pytest.mark.parametrize(
    "text,scope,mode",
    [
        ("set group limit 100", "group_limit", "set"),
        ("order budget 100", "order_hard_cap", "unspecified"),
    ],
)
def test_budget_scope_mode_and_domain_are_rejected(text, scope, mode):
    a = p.budget_act(scope=scope, change=mode, amount=100, quote=text)
    c = context()
    refused(cp.compile_plan(resolve(a, c, text), c, f.facts(original_text=text)))


def test_positive_budget_amount_then_scope_and_scope_then_amount():
    c = context()
    text = "set order limit to 1000"
    first = resolve(
        p.budget_act(scope="order_hard_cap", amount=1000, quote=text), c, text
    )
    plan = cp.compile_plan(first, c, f.facts(original_text=text))
    assert plan.status == "hypothetical" and plan.resulting_budget_limit == 1000
    for opening, act, answer in (
        (
            "change budget to 1000",
            p.budget_act(amount=1000, quote="change budget to 1000"),
            "for this order",
        ),
        (
            "set order limit",
            p.budget_act(scope="order_hard_cap", quote="set order limit"),
            "1000 rupees",
        ),
    ):
        ask = resolve(act, c, opening).proposed_question
        assert ask is not None
        pending = context(
            state={"pending": ask.model_dump(mode="json")},
            chat_revision=6,
            request_digest="second",
        )
        answered = resolve(p.pending_answer("fill_slot", quote=answer), pending, answer)
        plan = cp.compile_plan(
            answered, pending, f.facts(original_text=answer, chat_revision=6)
        )
        assert plan.kind == "would_mutate" and plan.status == "hypothetical", (
            answered,
            plan,
        )
        assert plan.budget_scope == "order_hard_cap" and plan.budget_amount == 1000
        assert plan.resulting_budget_limit == 1000
        assert plan.bound_resolution.decision.pending_lineage


@pytest.mark.parametrize(
    "change",
    [
        {"hard_cap": 50},
        {"saved_budget": 50, "extra_budget": 200},
        {"cart_revision": 20},
        {"lines": [f.line(quantity=4, line_total=1)], "hard_cap": 100},
        {
            "lines": [
                f.line("l2", "D0522", "Masala Dosa", restaurant="Other", line_total=140)
            ],
            "menu": [
                f.dish(),
                f.dish("D0522", "Masala Dosa", price=140, restaurant="Other"),
            ],
        },
        {
            "lines": [f.line("l2", "D0522", "Masala Dosa", line_total=140)],
            "menu": [
                f.dish(),
                f.dish("D0522", "Masala Dosa", price=140, allergens=["peanut"]),
            ],
            "rules": {"allergens": ["peanut"]},
        },
        {"rules": {"max_eta_minutes": 1}},
    ],
)
def test_full_candidate_basket_budget_lines_restaurant_allergen_and_eta(change):
    c, _, fs = request()
    r = resolve(
        p.add_act(
            p.target_named_dish("Vada Pav", quote="Vada Pav"),
            quote="add one Vada Pav",
        ),
        c,
        "add one Vada Pav",
    )
    refused(cp.compile_plan(r, c, {**fs, **change}))


def test_origin_spend_and_stale_read_actor_are_rejected():
    c = context(
        state={"result_set": p.two_card_result(spend=50)},
        visible_cards=p.two_cards(),
    )
    r = resolve(
        p.add_act(
            p.target_named_dish("Vada Pav", quote="Vada Pav"),
            quote="add one Vada Pav",
        ),
        c,
        "add one Vada Pav",
    )
    refused(cp.compile_plan(r, c, f.facts(original_text="add one Vada Pav")))

    read = resolve(p.browse_act(p.broad_subject()), context(), "show")
    refused(cp.compile_plan(read, context(), f.facts(actor="u2", original_text="show")))


def test_reused_resolution_in_different_matching_context_is_rejected():
    _c, r, fs = request()
    c2 = context(actor="u2", cart="u2", scope_key="other", request_digest="r2")
    fs2 = {**fs, "actor": "u2", "cart": "u2", "scope_key": "other"}
    refused(cp.compile_plan(r, c2, fs2))


def test_swap_positive_control_derives_two_from_source_line():
    text = "swap Vada Pav for Masala Dosa"
    c = context(
        state={"result_set": p.two_card_result()},
        visible_cards=p.two_cards(),
        own_lines=[p.own_line(quantity=2, line_total=184)],
    )
    r = resolve(
        p.swap_act(
            p.target_named_line("Vada Pav", quote="Vada Pav"),
            p.target_named_dish("Masala Dosa", quote="Masala Dosa"),
            quote=text,
        ),
        c,
        text,
    )
    fs = f.facts(
        original_text=text,
        lines=[f.line(quantity=2, line_total=184)],
        menu=[f.dish(), f.dish("D0522", "Masala Dosa", price=140)],
    )
    plan = cp.compile_plan(r, c, fs)
    assert plan.kind == "would_mutate"
    assert plan.status == "hypothetical"
    assert plan.operation == "swap"
    assert plan.target_line_id == "line-1"
    assert plan.replacement_dish_id == "D0522"
    assert plan.quantity is None
    assert plan.resulting_quantity == 2
    assert plan.new_total == 280


def test_malformed_resolution_and_missing_role_facts_fail_closed():
    refused(
        cp.compile_plan(
            sr.Resolution.model_construct(), context(), f.facts(original_text="add")
        )
    )
    c, r, fs = request()
    missing = {
        key: value
        for key, value in fs.items()
        if key not in ("is_host", "is_member", "saved_budget", "hard_cap", "rules")
    }
    refused(cp.compile_plan(r, c, missing))
