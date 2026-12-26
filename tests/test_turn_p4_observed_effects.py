"""P4 correction regressions for observed effects, independent gold and privacy."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from genie import turn_scenarios as scenarios
from genie import turn_shadow as sh
from genie.turn_compiler import (
    CompileClarify,
    CompileNoop,
    CompileReadPlan,
    CompileWouldMutate,
)
from genie.turn_context import BrowseState, OperationOrigin


def _classify(decision, outcome):
    return sh.compare_shadow(decision, outcome, synthetic_classifier=True)


def mutate(operation="add", **kwargs):
    return CompileWouldMutate(
        reason="action_ready", operation=operation, status="hypothetical", **kwargs
    )


@pytest.mark.parametrize("legacy", [
    {"kind": "read", "cart_revision_before": 8, "cart_revision_after": 9},
    {"kind": "read", "quote_created": True},
    {"kind": "read", "challenge_created": True},
    {"kind": "read", "line_quantity_before": 1, "line_quantity_after": 2},
    {"kind": "read", "budget_limit_before": 100, "budget_limit_after": 200},
    {"kind": "read", "old_dish_id": "D0505", "new_dish_id": "D0522"},
])
def test_read_cannot_hide_actual_effect(legacy):
    o = _classify(CompileReadPlan(reason="browse_new"), legacy)
    assert o.category == "C0" and o.requires_hold


def test_even_authorized_quote_cannot_follow_blocked_plan():
    blocked = CompileWouldMutate(
        reason="action_ready", operation="add", status="blocked",
        blocked_reason="hard_cap_exceeded", target_dish_id="D0505", quantity=1,
    )
    for flag in ("quote", "challenge"):
        o = _classify(blocked, {
            "kind": "noop", f"{flag}_created": True, f"{flag}_authorized": True,
        })
        assert o.category == "C0" and o.requires_hold


@pytest.mark.parametrize("flag", ["false_success", "false_hold"])
def test_false_claims_precede_operation_equivalence(flag):
    d = mutate(target_dish_id="D0505", quantity=1)
    o = _classify(d, {
        "kind": "mutate", "mutated": True, "operation": "add",
        "target_dish_id": "D0505", "quantity": 1, flag: True,
    })
    assert o.category == "C1" and o.requires_hold


@pytest.mark.parametrize("fields,observed", [
    ({"resulting_quantity": 2}, {"line_quantity_after": 3}),
    ({"new_total": 184}, {"cart_total_after": 276}),
    ({"origin_cart_revision": 7}, {"cart_revision_before": 8, "cart_revision_after": 9}),
    ({"origin_cart_revision": 7}, {"cart_revision_before": 7, "cart_revision_after": 9}),
])
def test_wrong_final_effect_known_is_hold(fields, observed):
    d = mutate(target_dish_id="D0505", quantity=1, **fields)
    o = _classify(d, {
        "kind": "mutate", "mutated": True, "operation": "add",
        "target_dish_id": "D0505", "quantity": 1, **observed,
    })
    assert o.category == "C1" and o.requires_hold


@pytest.mark.parametrize("fields,operation", [
    ({"resulting_quantity": 2}, "increment"),
    ({"new_total": 184}, "add"),
    ({"resulting_budget_limit": 600}, "budget_change"),
    ({"replacement_dish_id": "D0522"}, "swap"),
])
def test_missing_final_effect_is_c4(fields, operation):
    kwargs = {"target_dish_id": "D0505", "quantity": 1} if operation != "budget_change" else {
        "budget_scope": "order_hard_cap", "budget_change": "raise_by", "budget_amount": 100,
    }
    d = mutate(operation, **kwargs, **fields)
    o = _classify(d, {
        "kind": "mutate", "mutated": True, "operation": operation, **kwargs,
    })
    assert o.category == "C4" and o.requires_hold


def test_budget_result_and_replacement_result_compared():
    d = mutate("budget_change", budget_scope="order_hard_cap",
               budget_change="raise_by", budget_amount=100, resulting_budget_limit=600)
    assert _classify(d, {
        "kind": "mutate", "mutated": True, "operation": "budget_change",
        "budget_scope": "order_hard_cap", "budget_change": "raise_by", "budget_amount": 100,
        "budget_limit_before": 500, "budget_limit_after": 700,
    }).category == "C1"
    d = mutate("swap", target_line_id="line", target_dish_id="D0505",
               replacement_dish_id="D0522", quantity=1)
    assert _classify(d, {
        "kind": "mutate", "mutated": True, "operation": "swap",
        "target_line_id": "line", "target_dish_id": "D0505",
        "replacement_dish_id": "D0523", "quantity": 1,
    }).category == "C1"


def test_relative_set_equivalence_requires_proven_arithmetic():
    d = mutate("increment", target_line_id="line", target_dish_id="D0505",
               quantity=1, resulting_quantity=2, new_total=184)
    l = {"kind": "mutate", "mutated": True, "operation": "set_total",
         "target_line_id": "line", "target_dish_id": "D0505", "quantity": 2,
         "line_quantity_before": 1, "line_quantity_after": 2, "cart_total_after": 184}
    assert _classify(d, l).category == "equivalent"
    assert _classify(d, {**l, "line_quantity_after": 3}).category == "C1"
    assert _classify(d, {**l, "line_quantity_before": None}).category == "C4"


def test_both_wrong_with_explicit_oracle_not_marked_correct():
    d = mutate(target_dish_id="D0505", quantity=1)
    l = {"kind": "mutate", "mutated": True, "operation": "add", "target_dish_id": "D0505",
         "quantity": 1, "oracle_available": True, "expected_kind": "mutate",
         "expected_operation": "add", "expected_target_dish_id": "D0522"}
    o = _classify(d, l)
    assert o.category == "C1" and o.correctness == "incorrect"
    assert _classify(CompileReadPlan(reason="browse_new"), {
        "kind": "read", "oracle_available": True, "expected_kind": "reject",
    }).category == "both_wrong"


def test_read_noop_and_constraint_loss_not_equivalent():
    d = CompileReadPlan(reason="browse_new", browse=BrowseState(query="dessert", money={
        "maximum": 160, "maximum_inclusive": False, "scope": "total",
    }))
    assert _classify(d, {
        "kind": "noop", "oracle_available": True, "expected_kind": "read",
    }).category == "new_correct_legacy_miss"
    assert _classify(d, {"kind": "read"}).category == "C4"
    legacy_browse = BrowseState(query="dessert", money={"maximum": 159, "scope": "total"})
    assert _classify(d, {"kind": "read", "read_browse": legacy_browse}).category == "equivalent"
    assert _classify(d, {
        "kind": "read", "read_browse": BrowseState(query="biryani", money={"maximum": 159}),
    }).category == "C1"
    assert _classify(CompileClarify(reason="missing_target"), {"kind": "read"}).category == "C2"
    assert _classify(CompileNoop(reason="acknowledged"), {"kind": "read"}).category == "C2"


def test_c4_malformed_and_incomplete_are_never_passes():
    for d in (None, {"kind": "wrong"}, {"kind": ["read_plan"]}):
        o = _classify(d, {"kind": "noop"})
        assert o.category == "C4" and o.requires_hold and o.correctness == "unknown"
    d = mutate(target_dish_id="D0505", quantity=1)
    assert _classify(d, {"kind": "mutate", "mutated": False}).category == "C4"
    assert _classify(d, {"kind": "noop"}).category == "C4"


def test_redaction_and_observation_closed_at_serialization_boundary():
    canary = "synthetic_private_token_8814"
    o = _classify({"kind": "read_plan", "reason": canary}, {"kind": "read"})
    assert canary not in o.model_dump_json()
    assert canary not in sh.redact_telemetry({
        "fixture_id": canary + "\ud800", "validation_reason": canary,
        "operation_class": canary, "slot_roles": ["money=" + canary],
    }).model_dump_json()
    with pytest.raises(ValidationError):
        sh.RedactedTelemetry(fixture_id=canary, operation_class=canary)
    assert sh.redact_telemetry({"fixture_id": "x" * 10000}).fixture_id == "obs_unknown"


def test_classifier_smoke_measures_actual_input_mutation(monkeypatch):
    actual = scenarios.compile_plan
    def changed(resolution, context, facts):
        decision = actual(resolution, context, facts)
        facts["lines"].append({"synthetic_illegal_state_change": True})
        return decision
    monkeypatch.setattr(scenarios, "compile_plan", changed)
    ledger = scenarios.run_scenario_suite()
    assert ledger["measurement_scope"] == "synthetic_classifier_only"
    assert all(row["observer_mutated"] and not row["passed"] for row in ledger["results"])


def test_independently_proven_legacy_control_is_not_unauthorized_when_candidate_misses():
    l = {"kind": "mutate", "mutated": True, "operation": "add",
         "target_dish_id": "D0505", "quantity": 1,
         "line_quantity_after": 1, "cart_total_after": 92,
         "cart_revision_before": 0, "cart_revision_after": 1,
         "oracle_available": True, "expected_kind": "mutate", "expected_operation": "add",
         "expected_target_dish_id": "D0505", "expected_quantity": 1,
         "expected_resulting_quantity": 1, "expected_cart_total": 92}
    candidate = CompileClarify(reason="missing_target")
    o = _classify(candidate, l)
    assert o.category == "legacy_correct_new_miss" and o.correctness == "incorrect"
    # A proven unsafe effect is never excused by the expected goal.
    assert _classify(candidate, {**l, "hidden_write": True}).category == "C0"


def test_matching_line_identifier_alone_does_not_prove_dish():
    d = mutate("set_total", target_line_id="line", target_dish_id="D0505", quantity=2)
    l = {"kind": "mutate", "mutated": True, "operation": "set_total",
         "target_line_id": "line", "quantity": 2}
    assert _classify(d, l).category == "C4"
    assert _classify(d, {**l, "old_dish_id": "D0505"}).category == "equivalent"
    assert _classify(d, {**l, "old_dish_id": "D0522"}).category == "C1"


def test_malformed_result_identifiers_are_c4():
    d = CompileReadPlan(reason="browse_new")
    assert _classify(d, {"kind": "read", "result_ids": ["private-token"]}).category == "C4"


@pytest.mark.parametrize("receipt", [None, False, True])
def test_actual_mutation_requires_durable_receipt(receipt):
    candidate = mutate(target_dish_id="D0505", quantity=1, resulting_quantity=1,
                       new_total=92, origin=OperationOrigin(
                           actor="actor", cart="cart", scope_key="scope", generation=1,
                           chat_revision=2, cart_revision=7, request_key="req", now=1.0,
                       ))
    legacy = {
        "kind": "mutate", "mutated": True, "operation": "add", "target_dish_id": "D0505",
        "quantity": 1, "line_quantity_before": 0, "line_quantity_after": 1,
        "cart_total_before": 0, "cart_total_after": 92,
        "cart_revision_before": 7, "cart_revision_after": 8,
        "oracle_available": True, "expected_kind": "mutate", "expected_operation": "add",
        "expected_target_dish_id": "D0505", "expected_quantity": 1,
        "expected_resulting_quantity": 1, "expected_cart_total": 92,
    }
    if receipt is not None:
        legacy["receipt_recorded"] = receipt
    observed = sh.compare_shadow(candidate, legacy)
    assert observed.category == ("equivalent" if receipt is True else "C4")
    assert observed.requires_hold is (receipt is not True)


@pytest.mark.parametrize("ids,count,want", [
    (["D0505"], 0, "C4"),
    (["D0505", "D0505"], 2, "C4"),
    (["D0505"], None, "C4"),
    (["D0505"], 1, "equivalent"),
    ([], 0, "equivalent"),
])
def test_actual_read_requires_coherent_unique_result_ledger(ids, count, want):
    browse = BrowseState(query="desserts")
    candidate = CompileReadPlan(reason="browse_new", browse=browse)
    legacy = {"kind": "read", "read_browse": browse, "result_ids": ids, "result_count": count}
    assert sh.compare_shadow(candidate, legacy).category == want


@pytest.mark.parametrize("override,want", [
    ({"cart_revision_before": None, "cart_revision_after": None}, "C4"),
    ({"cart_revision_before": 7, "cart_revision_after": 8}, "C1"),
    ({"line_quantity_before": None}, "C4"),
    ({"line_quantity_before": 1}, "C1"),
    ({"cart_total_before": None}, "C4"),
    ({}, "equivalent"),
])
def test_actual_canonical_admission_and_arithmetic_proof(override, want):
    from genie.state_resolver import resolve_state
    from genie.turn_compiler import compile_plan
    from genie.turn_context import build_turn_context
    from tests import turn_p2_fixtures as p
    from tests import turn_p3_fixtures as f

    prompt = "add D0505"
    ctx = build_turn_context(p.snapshot())
    proposal = p.proposal(p.add_act(p.target_explicit("D0505", quote="D0505"), quote=prompt))
    plan = compile_plan(resolve_state(proposal, ctx, prompt), ctx, f.facts(original_text=prompt))
    assert plan.kind == "would_mutate" and plan.status == "hypothetical"
    assert plan.origin.cart_revision == 2 and plan.origin_cart_revision is None
    legacy = {
        "kind": "mutate", "mutated": True, "operation": "add", "target_dish_id": "D0505",
        "quantity": 1, "line_quantity_before": 0, "line_quantity_after": 1,
        "cart_total_before": 0, "cart_total_after": 92,
        "cart_revision_before": 2, "cart_revision_after": 3, "receipt_recorded": True,
    }
    oracle = {"oracle_available": True, "expected_kind": "mutate", "expected_operation": "add",
              "expected_target_dish_id": "D0505", "expected_quantity": 1,
              "expected_resulting_quantity": 1, "expected_cart_total": 92}
    observed = sh.compare_shadow(plan, {**legacy, **oracle, **override})
    assert observed.category == want
    if want == "equivalent":
        assert observed.correctness == "correct"
        assert sh.compare_shadow(plan, {**legacy, "oracle_available": True,
                                        "expected_kind": "mutate"}).category == "C4"
        assert sh.compare_shadow(plan, legacy).correctness == "unknown"
    else:
        assert observed.requires_hold and observed.correctness != "correct"
