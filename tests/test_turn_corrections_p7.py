"""Consolidated P7 origin-bound write mapping and positive-control regressions."""

from __future__ import annotations

import pytest

from genie import state_resolver as sr
from genie import turn_actions as wa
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
    a = p.add_act(p.target_ordinal(ordinal, quote=text), quote=text)
    r = resolve(a, c, text)
    facts = f.facts(
        original_text=text,
        menu=[f.dish(), f.dish("D0522", "Masala Dosa", price=140)],
    )
    return c, r, facts


def legitimate():
    text = "add one Vada Pav"
    c, _, fs = request(text)
    r = resolve(
        p.add_act(
            p.target_named_dish("Vada Pav", quote="Vada Pav"), quote=text
        ),
        c,
        text,
    )
    plan = cp.compile_plan(r, c, fs)
    assert plan.kind == "would_mutate" and plan.new_total == 92
    return plan, c, fs


def test_positive_named_add_maps_exactly():
    plan, c, fs = legitimate()
    result = wa.plan_write(plan, c, fs)
    assert isinstance(result, wa.WriteRequest)
    assert (result.operation, result.dish_id, result.quantity) == (
        "add", "D0505", 1
    )
    assert result.commerce_args() == {
        "operation": "add", "cart_id": "u1", "expected_revision": 2,
        "dish_id": "D0505", "quantity": 1,
    }


@pytest.mark.parametrize(
    "change",
    [
        {"actor": "u2", "cart": "u2"},
        {"cart_revision": 9},
        {"generation": 2},
        {"scope_key": "other"},
        {"chat_revision": 40},
        {"request_digest": "new-request", "payload_fingerprint": "payload-new-request"},
    ],
)
def test_old_plan_cannot_rebase_to_new_origin_or_request(change):
    plan, _, fs = legitimate()
    c2 = context(
        state={"result_set": p.two_card_result()},
        visible_cards=p.two_cards(),
        **{key: value for key, value in change.items()
           if key not in ("request_digest", "payload_fingerprint")},
    )
    facts2 = {
        **fs,
        **{key: value for key, value in change.items()
           if key in ("actor", "cart", "cart_revision", "generation", "scope_key", "chat_revision")},
    }
    if "request_digest" in change:
        c2 = tc.build_turn_context(p.snapshot(
            state={"result_set": p.two_card_result()},
            visible_cards=p.two_cards(),
            request_digest=change["request_digest"],
            payload_fingerprint=change["payload_fingerprint"],
        ))
    assert wa.plan_write(plan, c2, facts2).kind == "reject"


@pytest.mark.parametrize(
    "change",
    [
        {"hard_cap": 1},
        {"menu": [f.dish(available=False)]},
        {"rules": {"allergens": ["peanut"]}, "menu": [f.dish(allergens=["peanut"])]},
    ],
)
def test_old_plan_cannot_ignore_policy_or_catalogue_drift(change):
    plan, c, fs = legitimate()
    assert wa.plan_write(plan, c, {**fs, **change}).kind == "reject"


@pytest.mark.parametrize(
    "change",
    [
        {"preconditions": ("fabricated",)},
        {"preconditions": ()},
        {"new_total": None, "resulting_quantity": None},
        {"quantity": -2},
        {"factor": 6, "budget_amount": 300},
    ],
)
def test_forged_plan_shape_or_extra_fields_are_rejected(change):
    plan, c, fs = legitimate()
    result = wa.plan_write(plan.model_copy(update=change), c, fs)
    assert result.kind == "reject"


def test_fabricated_add_without_evidence_totals_or_origin_is_rejected():
    plan, c, fs = legitimate()
    for change in (
        {"selected_evidence": ()},
        {"new_total": None, "resulting_quantity": None},
        {"origin": None},
        {"source_frame": p.browse_raw(query="dosa")},
    ):
        assert wa.plan_write(plan.model_copy(update=change), c, fs).kind == "reject"

    fabricated = cp.CompileWouldMutate(
        operation="add", status="hypothetical", reason="action_ready",
        target_dish_id="D0505", quantity=1, resulting_quantity=1,
        new_total=92,
    )
    assert wa.plan_write(fabricated, c, fs).kind == "reject"


def test_positive_swap_derives_quantity_from_validated_source_line():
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
    assert plan.quantity is None
    assert plan.resulting_quantity == 2 and plan.new_total == 280
    out = wa.plan_write(plan, c, fs)
    assert isinstance(out, wa.WriteRequest)
    assert (out.operation, out.line_id, out.dish_id, out.quantity) == (
        "swap", "line-1", "D0522", 2
    )

    bad_replacement = plan.model_copy(update={"replacement_dish_id": "D0505"})
    assert wa.plan_write(bad_replacement, c, fs).kind == "reject"
    bad_total = plan.model_copy(update={"new_total": 140})
    assert wa.plan_write(bad_total, c, fs).kind == "reject"
    bad_count = plan.model_copy(update={"resulting_quantity": 1})
    assert wa.plan_write(bad_count, c, fs).kind == "reject"

    drift = context(
        state={"result_set": p.two_card_result()},
        visible_cards=p.two_cards(),
        own_lines=[p.own_line(quantity=2, line_total=184)],
        cart_revision=3,
    )
    assert wa.plan_write(plan, drift, {**fs, "cart_revision": 3}).kind == "reject"


def test_saved_budget_handoff_strict_role_and_account_binding():
    bad = wa.build_saved_budget_handoff(
        actor="u1", expected_profile_version=1, amount=100,
        scope_key="s", is_group=True, is_host="false",
    )
    assert bad.kind == "reject"
    assert wa.build_saved_budget_handoff(
        actor="u1", expected_profile_version=1, amount=100,
        scope_key="s", is_group="false", is_host=True,
    ).kind == "reject"
    guest = wa.build_saved_budget_handoff(
        actor="u1", expected_profile_version=1, amount=100,
        scope_key="s", is_group=True, is_host=False,
    )
    assert guest.kind == "reject" and guest.reason == "role_not_permitted"
    ok = wa.build_saved_budget_handoff(
        actor="u1", expected_profile_version=1, amount=100,
        scope_key="s", is_group=False, is_host=True,
    )
    assert ok.kind == "saved_budget_handoff"
    assert ok.account_scope == "self"
    assert ok.intent == "saved_profile_budget_update"
    assert "sorted_cart_locks" in ok.preconditions
    assert "account_profile_guard" in ok.preconditions


def test_clear_own_and_saved_profile_remain_disabled_or_delegated():
    _plan, c, fs = legitimate()
    clear = cp.CompileWouldMutate(
        operation="clear_own", status="blocked",
        reason="action_blocked", blocked_reason="clear_own_not_enabled",
        preconditions=("atomic_receipt",),
    )
    assert wa.plan_write(clear, c, fs).kind == "reject"
    blocked_saved = cp.CompileWouldMutate(
        operation="budget_change", status="blocked", reason="action_ready",
        budget_scope="saved_profile", budget_change="set",
        budget_amount=1000, resulting_budget_limit=1000,
        blocked_reason="saved_profile_requires_existing_route",
    )
    assert wa.plan_write(blocked_saved, c, fs).blocked_reason == (
        "saved_profile_requires_existing_route"
    )
