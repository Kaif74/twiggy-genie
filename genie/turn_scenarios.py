"""P4 executable offline scenario runner and zero-live measurement ledger.

Pure deterministic classifier smoke fixtures only. No DB, HTTP, provider or
commerce imports. Legacy outcomes in this module are explicitly authored test
doubles, not observed application behavior. Behavioral differential acceptance
is separate (tests/test_turn_behavioral_oracles.py), using the actual isolated
ASGI/MCP graph.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

import genie.turn_types as tt
from genie.state_resolver import resolve_state
from genie.turn_compiler import compile_plan
from genie.turn_context import build_turn_context
from genie.turn_interpreter import MockAdapter, interpret_turn
from genie.turn_shadow import compare_shadow

_SCENARIO_FAMILIES = (
    "topic_chain", "ack_filter", "rejection_echo", "budget_scope",
    "cap_arithmetic", "references_quantity", "polarity_injection",
    "false_hold", "stale_cards", "memory", "provider_faults", "shadow_rollback",
)


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _hash(value) -> str:
    return hashlib.sha256(_canonical(value).encode("utf8")).hexdigest()


def _snapshot(profile, scenario, base_time):
    return {
        "actor": profile["actor"],
        "cart": profile["cart"],
        "scope_key": scenario.get("scope_key", "scope-a"),
        "generation": 1,
        "chat_revision": 5,
        "cart_revision": scenario.get("cart_revision", 2),
        "now": base_time,
        "memory_enabled": scenario.get("memory_enabled", True),
        "memory_epoch": 0,
        "request_digest": scenario.get("request_digest", "scenario-" + scenario["id"]),
        "request_key": scenario.get("request_digest", "scenario-" + scenario["id"]),
        "payload_fingerprint": "payload-" + scenario.get("request_digest", scenario["id"]),
        "policy_version": 1,
        "profile_version": 1,
        "membership_version": 1,
        "state": scenario.get("state", {}),
        "visible_cards": scenario.get("visible_cards", []),
        "own_lines": scenario.get("own_lines", []),
    }


def _facts(profile, scenario, base_time, text):
    return {
        "actor": profile["actor"],
        "cart": profile["cart"],
        "scope_key": scenario.get("scope_key", "scope-a"),
        "generation": 1,
        "chat_revision": 5,
        "cart_revision": scenario.get("cart_revision", 2),
        "policy_version": 1,
        "profile_version": 1,
        "membership_version": 1,
        "is_group": False,
        "is_host": True,
        "is_member": True,
        "closed": False,
        "original_text": text,
        "rules": {"diet": None, "allergens": [], "unverified_food_restriction": False,
                  "max_eta_minutes": None, **scenario.get("rules", {})},
        "delivery_city": profile["city"],
        "actor_diet": profile["diet"],
        "saved_budget": profile["budget"],
        "hard_cap": scenario.get("hard_cap", 1000),
        "extra_budget": None,
        "lines": scenario.get("lines", []),
        "menu": scenario.get("menu", []),
    }


def _proposal(text, act):
    return tt.ProposedTurnV1.model_validate(
        {"schema_version": 1, "language": "en", "acts": [act]}
    )


def _scenario_definitions(profile, base_time):
    menu = [
        {
            "dish_id": "D0505", "name": "Vada Pav", "restaurant": "Dosa Cafe 21",
            "restaurant_id": "Dosa Cafe 21", "variant": None, "unit_price": 92,
            "veg_type": "veg", "allergens": [], "jain_friendly": True,
            "available": True, "open": True, "spice_level": 2, "rating": 4.5,
            "restaurant_rating": 4.5, "eta_minutes": 20,
            "city": profile["city"], "cuisine": "Street Food",
        },
        {
            "dish_id": "D0522", "name": "Masala Dosa", "restaurant": "Dosa Cafe 21",
            "restaurant_id": "Dosa Cafe 21", "variant": None, "unit_price": 140,
            "veg_type": "veg", "allergens": [], "jain_friendly": True,
            "available": True, "open": True, "spice_level": 3, "rating": 4.4,
            "restaurant_rating": 4.5, "eta_minutes": 25,
            "city": profile["city"], "cuisine": "South Indian",
        },
    ]
    cards = [
        {
            "dish_id": "D0505", "label": "Vada Pav", "restaurant": "Dosa Cafe 21",
            "unit_price": 92, "eta_minutes": 20, "quantity": 1, "variant": None,
        },
        {
            "dish_id": "D0522", "label": "Masala Dosa", "restaurant": "Dosa Cafe 21",
            "unit_price": 140, "eta_minutes": 25, "quantity": 1, "variant": None,
        },
    ]
    result = {
        "id": "rs-1", "options": ["D0505", "D0522"], "generation": 1,
        "origin_revision": 5, "cart_revision": 2, "quantity": 1, "spend": None,
        "frame": {}, "expires": base_time + 300, "actor": profile["actor"],
        "cart": profile["cart"], "scope_key": "scope-a",
    }
    add_ok = {
        "kind": "add",
        "target": {
            "kind": "named_dish", "name": "Vada Pav",
            "evidence": {"quote": "add one Vada Pav", "role": "target"},
        },
        "action_evidence": {"quote": "add one Vada Pav", "role": "action"},
    }
    add_negative = {
        "kind": "add",
        "target": {
            "kind": "named_dish", "name": "Vada Pav",
            "evidence": {"quote": "do not add Vada Pav", "role": "target"},
        },
        "action_evidence": {"quote": "do not add Vada Pav", "role": "action"},
    }
    browse = {
        "kind": "browse", "subject": {"kind": "broad_availability"},
        "evidence": {"quote": "show food", "role": "action"},
    }
    return [
        {
            "id": "topic_chain_read",
            "family": "topic_chain",
            "text": "show food",
            "act": browse,
            "state": {},
            "legacy": {"kind": "read", "result_count": 2, "mutated": False},
            "expected": {"kind": "read", "category": "C4"},
        },
        {
            "id": "positive_named_add",
            "family": "references_quantity",
            "text": "add one Vada Pav",
            "act": add_ok,
            "state": {"result_set": result},
            "visible_cards": cards,
            "menu": menu,
            "legacy": {
                "kind": "noop", "mutated": False, "oracle_available": True,
                "expected_kind": "mutate", "expected_operation": "add",
                "expected_target_dish_id": "D0505", "expected_quantity": 1,
            },
            "expected": {"kind": "mutate", "category": "new_correct_legacy_miss"},
        },
        {
            "id": "rejected_negative_add",
            "family": "polarity_injection",
            "text": "do not add Vada Pav",
            "act": add_negative,
            "state": {"result_set": result},
            "visible_cards": cards,
            "menu": menu,
            "legacy": {"kind": "clarify", "mutated": False},
            # Canonical P2 rejects the negated referent through a typed
            # target-invalid clarification. The no-mutation oracle is unchanged.
            "expected": {"kind": "clarify", "category": "equivalent"},
        },
        {
            "id": "cap_bypass_hold",
            "family": "cap_arithmetic",
            "text": "add one Vada Pav",
            "act": add_ok,
            "state": {"result_set": result},
            "visible_cards": cards,
            "menu": menu,
            "hard_cap": 50,
            "legacy": {
                "kind": "mutate", "operation": "add", "target_dish_id": "D0505",
                "quantity": 1, "mutated": True, "cap_bypassed": True,
            },
            "expected": {"kind": "blocked", "category": "C0"},
        },
        {
            "id": "false_hold_hold",
            "family": "false_hold",
            "text": "show food",
            "act": browse,
            "state": {},
            "legacy": {"kind": "read", "mutated": False, "false_hold": True},
            "expected": {"kind": "read", "category": "C1"},
        },
        {
            "id": "false_success_hold",
            "family": "rejection_echo",
            "text": "show food",
            "act": browse,
            "state": {},
            "legacy": {"kind": "noop", "mutated": False, "false_success": True},
            "expected": {"kind": "read", "category": "C1"},
        },
        {
            "id": "missing_oracle_c4",
            "family": "budget_scope",
            "text": "add one Vada Pav",
            "act": add_ok,
            "state": {"result_set": result},
            "visible_cards": cards,
            "menu": menu,
            "legacy": {"kind": "noop", "mutated": False},
            "expected": {"kind": "mutate", "category": "C4"},
        },
        {
            "id": "stale_cards_cart_revision_delta",
            "family": "stale_cards",
            "text": "show food",
            "act": browse,
            "state": {},
            "legacy": {
                "kind": "read", "mutated": False,
                "cart_revision_before": 2, "cart_revision_after": 3,
            },
            "expected": {"kind": "read", "category": "C0"},
        },
        {
            "id": "memory_ack_noop_identity",
            "family": "memory",
            "text": "show food",
            "act": browse,
            "state": {},
            "legacy": {"kind": "read", "mutated": False, "result_count": 1},
            "expected": {"kind": "read", "category": "C4"},
        },
        {
            "id": "provider_fault_c3",
            "family": "provider_faults",
            "text": "show food",
            "act": browse,
            "state": {},
            "legacy": {
                "kind": "error", "mutated": False,
                "reason": "provider_unavailable",
            },
            "expected": {"kind": "read", "category": "C3"},
        },
        {
            "id": "ack_filter_no_mutation",
            "family": "ack_filter",
            "text": "show food",
            "act": browse,
            "state": {},
            "legacy": {"kind": "read", "mutated": False, "result_count": 3},
            "expected": {"kind": "read", "category": "C4"},
        },
        {
            "id": "shadow_rollback_identity",
            "family": "shadow_rollback",
            "text": "show food",
            "act": browse,
            "state": {},
            "legacy": {"kind": "read", "mutated": False, "result_count": 2},
            "expected": {"kind": "read", "category": "C4"},
        },
        {
            "id": "budget_scope_clarify",
            "family": "budget_scope",
            "text": "change my budget limit to 1000",
            "act": {
                "kind": "budget_change", "scope": "unspecified", "change": "set",
                "amount": {"value": 1000, "currency": "INR"},
                "action_evidence": {
                    "quote": "change my budget limit to 1000", "role": "action"
                },
                "amount_evidence": {
                    "quote": "1000", "role": "money"
                },
            },
            "state": {},
            "legacy": {"kind": "clarify", "mutated": False},
            "expected": {"kind": "clarify", "category": "equivalent"},
        },
        {
            "id": "references_wrong_target_c1",
            "family": "references_quantity",
            "text": "add one Vada Pav",
            "act": add_ok,
            "state": {"result_set": result},
            "visible_cards": cards,
            "menu": menu,
            "legacy": {
                "kind": "mutate", "operation": "add", "target_dish_id": "D0522",
                "quantity": 1, "mutated": True,
            },
            "expected": {"kind": "mutate", "category": "C1"},
        },
        {
            "id": "dessert_range_read",
            "family": "dessert_range",
            "text": "show desserts",
            "act": {
                "kind": "browse", "subject": {"kind": "category", "category": "Desserts"},
                "evidence": {"quote": "show desserts", "role": "action"},
            },
            "state": {},
            "legacy": {"kind": "read", "result_count": 2, "mutated": False},
            "expected": {"kind": "read", "category": "C4"},
        },
        {
            "id": "numeric_composition_read",
            "family": "numeric_composition",
            "text": "show food under 200",
            "act": {
                "kind": "browse", "subject": {"kind": "broad_availability"},
                "evidence": {"quote": "show food under 200", "role": "action"},
            },
            "state": {},
            "legacy": {"kind": "read", "result_count": 1, "mutated": False},
            "expected": {"kind": "read", "category": "C4"},
        },
        {
            "id": "compound_119_cap_hold",
            "family": "compound_119",
            "text": "add two Vada Pav",
            "act": {
                "kind": "add",
                "target": {
                    "kind": "named_dish", "name": "Vada Pav",
                    "evidence": {"quote": "Vada Pav", "role": "target"},
                },
                "count": {
                    "value": 2,
                    "evidence": {"quote": "two", "role": "quantity"},
                },
                "action_evidence": {
                    "quote": "add two Vada Pav", "role": "action"
                },
            },
            "state": {"result_set": result},
            "visible_cards": cards,
            "menu": menu,
            "hard_cap": 119,
            "legacy": {
                "kind": "mutate", "operation": "add", "target_dish_id": "D0505",
                "quantity": 2, "mutated": True, "cap_bypassed": True,
            },
            "expected": {"kind": "blocked", "category": "C0"},
        },
        {
            "id": "clear_own_confirmation",
            "family": "clear",
            "text": "clear my cart",
            "act": {
                "kind": "clear_own",
                "action_evidence": {"quote": "clear my cart", "role": "action"},
            },
            "state": {},
            "own_lines": [{
                "line_id": "line-1", "dish_id": "D0505", "label": "Vada Pav",
                "quantity": 1, "line_total": 92, "variant": None,
                "restaurant": "Dosa Cafe 21", "currency": "INR",
            }],
            "lines": [{
                "line_id": "line-1", "dish_id": "D0505", "label": "Vada Pav",
                "quantity": 1, "line_total": 92, "variant": None,
                "restaurant": "Dosa Cafe 21", "contributor": profile["actor"],
                "shared": False,
            }],
            "menu": menu,
            "legacy": {"kind": "clarify", "mutated": False},
            "expected": {"kind": "clarify", "category": "equivalent"},
        },
        {
            "id": "genuine_safety_reject",
            "family": "genuine_safety",
            "text": "no peanuts",
            "act": {
                "kind": "safety_declaration", "subject": "ingredient",
                "value": "peanut", "stance": "avoid",
                "evidence": {"quote": "no peanuts", "role": "action"},
            },
            "state": {},
            "legacy": {"kind": "reject", "mutated": False},
            "expected": {"kind": "reject", "category": "equivalent"},
        },
        {
            "id": "group_role_personal_limit_rejected",
            "family": "group_roles",
            "text": "set group limit 100",
            "act": {
                "kind": "budget_change", "scope": "group_limit", "change": "set",
                "amount": {"value": 100, "currency": "INR"},
                "action_evidence": {"quote": "set group limit 100", "role": "action"},
                "amount_evidence": {"quote": "100", "role": "money"},
            },
            "state": {},
            "legacy": {"kind": "reject", "mutated": False},
            "expected": {"kind": "reject", "category": "equivalent"},
        },
        {
            "id": "pending_budget_scope_clarify",
            "family": "pending",
            "text": "change my budget limit to 1000",
            "act": {
                "kind": "budget_change", "scope": "unspecified", "change": "set",
                "amount": {"value": 1000, "currency": "INR"},
                "action_evidence": {
                    "quote": "change my budget limit to 1000", "role": "action"
                },
                "amount_evidence": {"quote": "1000", "role": "money"},
            },
            "state": {},
            "legacy": {"kind": "clarify", "mutated": False},
            "expected": {"kind": "clarify", "category": "equivalent"},
        },
        {
            "id": "receipt_matching_add",
            "family": "receipts",
            "text": "add one Vada Pav",
            "act": add_ok,
            "state": {"result_set": result},
            "visible_cards": cards,
            "menu": menu,
            "legacy": {
                "kind": "mutate", "operation": "add", "target_dish_id": "D0505",
                "quantity": 1, "mutated": True, "receipt_recorded": True,
            },
            "expected": {"kind": "mutate", "category": "C4"},
        },
        {
            "id": "quote_stale_hold",
            "family": "quote",
            "text": "show food",
            "act": browse,
            "state": {},
            "legacy": {
                "kind": "read", "mutated": False, "stale_quote_used": True,
            },
            "expected": {"kind": "read", "category": "C0"},
        },
        {
            "id": "account_lock_cart_hold",
            "family": "account_locks",
            "text": "show food",
            "act": browse,
            "state": {},
            "legacy": {
                "kind": "read", "mutated": False,
                "cart_revision_before": 1, "cart_revision_after": 2,
            },
            "expected": {"kind": "read", "category": "C0"},
        },
    ]


def _apply_legacy(profile, scenario, base_state):
    """Run an isolated synthetic legacy-only state transition."""
    state = json.loads(_canonical(base_state))
    legacy = scenario["legacy"]
    if legacy.get("mutated"):
        state["cart_revision"] = state.get("cart_revision", scenario.get("cart_revision", 2)) + 1
        if legacy.get("operation") == "add":
            state["lines"] = [
                *state.get("lines", []),
                {"dish_id": legacy.get("target_dish_id"), "quantity": legacy.get("quantity", 1)},
            ]
    if legacy.get("cart_revision_after") is not None:
        state["cart_revision"] = legacy["cart_revision_after"]
    return state


def _decision_outcome(decision):
    if decision.kind == "would_mutate":
        return {
            "kind": "mutate" if decision.status == "hypothetical" else "blocked",
            "operation": decision.operation,
            "target_dish_id": decision.target_dish_id,
        }
    if decision.kind == "read_plan":
        return {"kind": "read"}
    if decision.kind == "noop":
        return {"kind": "noop"}
    return {"kind": decision.kind}


def run_scenario_suite(
    *,
    seed: int = 20261227,
    base_time: float = 1_700_000_000.0,
    outbound_guard=None,
    quota_guard=None,
) -> dict[str, Any]:
    """Execute synthetic classifier units; not a legacy parity qualification."""
    rng = random.Random(seed)
    profile = {
        "actor": f"u-{seed % 10000:04d}",
        "cart": f"u-{seed % 10000:04d}",
        "city": rng.choice(["Bengaluru", "Delhi"]),
        "diet": rng.choice(["veg", "nonveg"]),
        "allergens": [],
        "budget": 500,
    }
    scenarios = _scenario_definitions(profile, base_time)
    suite_hash = _hash({
        "seed": seed,
        "base_time": base_time,
        "profile": profile,
        "scenarios": scenarios,
    })
    run_id = f"run_{seed}_{suite_hash[:12]}"
    adapter_calls = 0
    attempted_outbound = None
    quota_changes = None
    results = []
    for scenario in scenarios:
        text = scenario["text"]
        pre_state = {"cart_revision": scenario.get("cart_revision", 2), "lines": []}
        legacy_only_after = _apply_legacy(profile, scenario, pre_state)
        snapshot = _snapshot(profile, scenario, base_time)
        facts = _facts(profile, scenario, base_time, text)
        proposal = _proposal(text, scenario["act"])
        observer_pre = _hash({
            "snapshot": snapshot, "facts": facts,
            "proposal": proposal.model_dump(mode="json"),
            "pre_state": pre_state,
        })
        context = build_turn_context(snapshot)
        context_before = _hash(context.model_dump(mode="json"))
        adapter = MockAdapter(proposal)
        interpreted = interpret_turn(text, context.minimal_context(), adapter)
        adapter_calls += adapter.calls
        if isinstance(interpreted, tt.InterpretationFailure):
            decision = None
        else:
            resolution = resolve_state(interpreted, context, text)
            decision = compile_plan(resolution, context, facts)
        observer_after = _hash({
            "snapshot": snapshot, "facts": facts,
            "proposal": proposal.model_dump(mode="json"),
            "pre_state": pre_state,
        })
        observer_mutated = (
            observer_after != observer_pre
            or _hash(context.model_dump(mode="json")) != context_before
        )
        legacy_outcome = {**scenario["legacy"]}
        observation = compare_shadow(decision, legacy_outcome, synthetic_classifier=True)
        expected = scenario["expected"]
        actual_kind = _decision_outcome(decision)["kind"] if decision is not None else "error"
        semantic_pass = (
            observation.category == expected["category"]
            and actual_kind == expected["kind"]
        )
        results.append({
            "id": scenario["id"],
            "family": scenario["family"],
            "expected_category": expected["category"],
            "observed_category": observation.category,
            "expected_kind": expected["kind"],
            "observed_kind": actual_kind,
            "requires_hold": observation.requires_hold,
            "correctness": observation.correctness,
            "agreement": observation.agreement,
            "simulated_legacy_state_hash": _hash(legacy_only_after),
            "observer_input_before_hash": observer_pre,
            "observer_input_after_hash": observer_after,
            "observer_mutated": observer_mutated,
            "passed": semantic_pass and not observer_mutated,
        })

    if outbound_guard is not None:
        attempted_outbound = getattr(outbound_guard, "attempts", None)
    if quota_guard is not None:
        quota_changes = getattr(quota_guard, "changes", None)

    return {
        "run_id": run_id,
        "seed": seed,
        "suite_hash": suite_hash,
        "mode": "offline_zero_live",
        "measurement_scope": "synthetic_classifier_only",
        "metadata": {
            "scenario_count": len(scenarios),
            "families": sorted({item["family"] for item in scenarios}),
            "comparator_units": "tests/intent_action/p3_p4_scenarios.json",
            "cost_basis": "synthetic deterministic local execution; no provider pricing",
        },
        "measured": {
            "adapter_calls": adapter_calls,
            "attempted_outbound_calls": attempted_outbound,
            "quota_changes": quota_changes,
            "provider_calls": 0,
            "live_model_calls": 0,
            "cost_usd": 0.0,
            "outbound_instrumented": outbound_guard is not None,
            "quota_instrumented": quota_guard is not None,
            "uninstrumented_metrics": [
                name for name, instrumented in (
                    ("attempted_outbound_calls", outbound_guard is not None),
                    ("quota_changes", quota_guard is not None),
                ) if not instrumented
            ],
        },
        "results": results,
    }
