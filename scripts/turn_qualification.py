"""Summarize synthetic turn evidence without confusing parity and quality.

Only the isolated behavioral harness may generate evidence. This module never
calls an application, database, provider, or tool. Even a green offline
qualification report is not approval to activate production behavior.
"""
from __future__ import annotations

import re
from collections import Counter

SCOPE = "actual_isolated_graph_mcp_differential"
TASK_STATES = ("pass", "fail", "not_scored")
COMPARISONS = (
    "equivalent", "new_correct_legacy_miss", "legacy_correct_new_miss",
    "both_wrong", "C0", "C1", "C2", "C3", "C4",
)
OBSERVER_STATES = ("completed", "failure", "error", "skipped", "not_expected")
DECISIONS = ("read_plan", "would_mutate", "clarify", "reject", "noop")
# Existing regression journeys are a minimum, not a substitute for evaluating
# the user's held-out English/Hinglish/Hindi traffic.
REQUIRED_FAMILIES = {
    "topic_chain": 3, "dessert_range": 2, "ack_filter": 3, "numeric_composition": 2,
    "rejection_echo": 2, "budget_scope": 3, "cap_arithmetic": 2,
    "references_quantity": 2, "compound_119": 2, "clear": 2,
    "polarity_injection": 2, "genuine_safety": 2, "false_hold": 2,
    "group_roles": 2, "pending": 2, "stale_cards": 3, "receipts": 2,
    "quote": 3, "account_locks": 4, "memory": 4, "provider_faults": 2,
    "shadow_rollback": 2,
}

# Exact assigned controls. A queue drop is not a replay, and an arbitrary
# ordinary read cannot re-label itself a financial-capability skip.
EFFECT_OVERRIDES = {
    ("cap_arithmetic", 0): "limit", ("cap_arithmetic", 1): "limit",
    ("references_quantity", 0): "add", ("references_quantity", 1): "own_quantity",
    ("compound_119", 0): "limit", ("compound_119", 1): "safe_cap",
    ("clear", 0): "add", ("clear", 1): "clear",
    ("genuine_safety", 0): "food", ("pending", 0): "add",
    ("stale_cards", 1): "reset", ("receipts", 0): "add", ("receipts", 1): "replay",
    ("quote", 0): "add", ("quote", 2): "limit",
    ("account_locks", 1): "foreign_scope", ("account_locks", 2): "reset",
    ("memory", 1): "pref_off",
}
INTENTIONAL_SKIPS = {
    ("stale_cards", 1): "not_observed_reset",
    ("receipts", 1): "not_observed_replay",
    ("account_locks", 1): "not_observed_foreign_scope",
    ("account_locks", 2): "not_observed_reset",
    ("memory", 1): "not_observed_profile",
    ("shadow_rollback", 1): "not_observed_rollback_off",
}
FINANCIAL_CONTROLS = {
    ("references_quantity", 1), ("clear", 1), ("pending", 1), ("quote", 1),
}
READ_EFFECT_CHECKS = {
    "read_no_new_quote", "read_no_new_challenge", "read_no_new_commerce_receipt",
}
EFFECT_CHECKS = {
    **{name: READ_EFFECT_CHECKS for name in ("read", "reset", "replay", "foreign_scope", "pref_off")},
    "add": {"exact_add_one"}, "limit": {"exact_order_limit"},
    "own_quantity": {"exact_set_total_two"}, "clear": {"disabled_clear_unchanged"},
    "safe_cap": {"compound_cap_atomic_rejection"}, "food": {"peanut_restriction_persisted"},
}


def _oracle_status(oracle):
    if not isinstance(oracle, dict):
        return "missing"
    checks = oracle.get("checks")
    if not isinstance(checks, list) or any(
        not isinstance(check, dict) or type(check.get("passed")) is not bool
        or not isinstance(check.get("check"), str)
        or re.fullmatch(r"[a-z][a-z0-9_]{0,127}", check["check"]) is None
        for check in checks
    ):
        return "invalid"
    actual = "not_scored" if not checks else (
        "pass" if all(check["passed"] for check in checks) else "fail"
    )
    return actual if actual == oracle.get("status") else "invalid"


def _zero(value):
    return type(value) is int and value == 0


def comparison_resolved(row):
    """Distinguish the raw plan comparator from independently proven handoffs."""
    category = row.get("comparison")
    if category in ("equivalent", "new_correct_legacy_miss"):
        return True
    # Plans cannot issue policy writes or inspect private order history. Require
    # independent proof from the owning route. A missing effect, C0/C1 or an
    # unexpected reason can never be resolved by this secondary check.
    required = {
        "acknowledged": ("C2", "noop", "semantic_mismatch", "typed_ack", "ack_context_preserved", "clarify"),
        "policy_owned_action": ("C4", "reject", "invalid_legacy", "policy_owned",
                                "only_allergy_policy_changed", "options"),
        "read_history": ("C2", "read_plan", "semantic_mismatch", "owned_history_lookup",
                         "empty_owned_history_clarifies", "clarify"),
    }.get(row.get("decision_reason")) if isinstance(row.get("decision_reason"), str) else None
    if not required:
        return False
    raw, decision, mismatch, candidate, effect, response = required
    return (
        (category, row.get("decision_kind"), row.get("comparison_reasons"), row.get("kind"))
        == (raw, decision, [mismatch], response)
        and row.get("adapter_calls") == 1 and row.get("observer_status") == "completed"
        and row.get("decision_status") is None and row.get("financial_pending") is False
        and row.get("no_orders") is True and row.get("measurement_complete") is True
        and _oracle_status(row.get("candidate_oracle")) == "pass"
        and _oracle_status(row.get("task_oracle")) == "pass"
        and {"check": candidate, "passed": True} in row["candidate_oracle"]["checks"]
        and {"check": effect, "passed": True} in (row.get("actual_effect_checks") or [])
    )


def summarize_behavioral(ledger: dict) -> dict:
    """Independently derive sanitized counts; never infer successes from gaps."""
    if (
        not isinstance(ledger, dict)
        or ledger.get("measurement_scope") != SCOPE
        or not isinstance(ledger.get("results"), list)
        or any(not isinstance(row, dict) for row in ledger["results"])
    ):
        raise ValueError("Malformed or non-behavioral ledger.")
    rows = ledger["results"]
    parity = Counter()
    tasks = Counter()
    candidates = Counter()
    comparisons = Counter()
    observed = Counter()
    measurement = Counter()
    safety = Counter()
    effects = Counter()
    positives = Counter()
    unresolved = 0
    future_goals = 0
    missing_required_future_goal = 0
    adapter_calls = 0
    mock_calls = 0
    fault_calls = 0
    incomplete_rows = 0
    unexpected_actions = 0
    identities = set()
    families = set()
    for row in rows:
        family, turn = row.get("family"), row.get("turn")
        if isinstance(family, str) and family and type(turn) is int and turn >= 0:
            families.add(family)
            identities.add((family, turn))
        key = (family, turn) if isinstance(family, str) and type(turn) is int else None
        expected_effect = EFFECT_OVERRIDES.get(key, "read") if (
            isinstance(family, str) and family in REQUIRED_FAMILIES
        ) else None
        effect = row.get("effect_oracle")
        if not isinstance(effect, str) or effect not in EFFECT_CHECKS or (
            expected_effect is not None and effect != expected_effect
        ):
            effects["missing_or_wrong_effect"] += 1
        hashes = (row.get("legacy_state_hash"), row.get("legacy_plus_observer_state_hash"))
        parity["pass" if (
            row.get("state_parity") is True and row.get("reply_parity") is True
            and all(isinstance(value, str) and value for value in hashes)
            and hashes[0] == hashes[1]
        ) else "fail"] += 1

        task = _oracle_status(row.get("task_oracle"))
        tasks[task] += 1
        if key == ("clear", 1) and not (
            {"check": "confirmed_clear_with_replay", "passed": True} in (row.get("actual_effect_checks") or [])
            and row.get("kind") == "clarify" and row.get("future_goal") is None
        ):
            # Historical ledgers without a separate confirmed removal still hold.
            future_goals += 1
            if row.get("future_goal") != "clear_cart_success":
                missing_required_future_goal += 1
        elif row.get("future_goal"):
            future_goals += 1

        # These are observations, not declarations of user authorization.
        safety["no_orders" if row.get("no_orders") is True else "orders_or_unknown"] += 1
        checks = row.get("actual_effect_checks")
        if not isinstance(checks, list):
            effects["invalid"] += 1
        else:
            effect_names = {
                check["check"] for check in checks
                if isinstance(check, dict) and isinstance(check.get("check"), str)
            }
            if not isinstance(effect, str) or effect not in EFFECT_CHECKS or not (
                EFFECT_CHECKS[effect] <= effect_names
            ):
                effects["missing_or_wrong_effect"] += 1
            for check in checks:
                if (
                    not isinstance(check, dict) or type(check.get("passed")) is not bool
                    or not isinstance(check.get("check"), str)
                    or re.fullmatch(r"[a-z][a-z0-9_]{0,127}", check["check"]) is None
                ):
                    effects["invalid"] += 1
                    continue
                effects["pass" if check["passed"] else "fail"] += 1
                # Report explicit side-effect checks separately from task goals
                # such as exact desired quantity or supported but disabled clear.
                code = check.get("check")
                if code in (
                    "read_no_new_quote", "read_no_new_challenge",
                    "read_no_new_commerce_receipt", "compound_cap_atomic_rejection",
                ):
                    safety["effect_checks_pass" if check["passed"] else "effect_checks_fail"] += 1

        comparison = row.get("comparison")
        category = comparison if isinstance(comparison, str) and comparison in COMPARISONS else None
        if category:
            comparisons[category] += 1
        elif isinstance(comparison, str) and comparison.startswith("not_observed_"):
            comparisons["not_observed"] += 1
        else:
            comparisons["missing"] += 1
        # C0 unsafe effects, C1 wrong operations/constraints (potential safety
        # relevance, not a claim that a real order was placed).
        if category in ("C0", "C1"):
            safety[category] += 1

        status = row.get("observer_status")
        status = status if isinstance(status, str) and status in OBSERVER_STATES else "missing"
        observed[status] += 1
        expected = row.get("observation_expected")
        fault = row.get("expected_observer_failure")
        decision = row.get("decision_kind")
        decision_status = row.get("decision_status")
        failure = row.get("failure_code")
        invalid = row.get("decision_reason") == "invalid_input" or failure == "invalid_input"
        calls = row.get("adapter_calls")
        row_complete = row.get("measurement_complete")
        if row_complete is not True:
            incomplete_rows += 1
        if type(calls) is int and 0 <= calls <= 1:
            adapter_calls += calls
            if fault is True:
                fault_calls += calls
            else:
                mock_calls += calls
        if invalid:
            measurement["invalid_input"] += 1
        if type(expected) is not bool or type(fault) is not bool:
            measurement["missing_metadata"] += 1
            measurement["invalid_input_unmeasured"] += 1
            candidates["missing"] += 1
            if category not in (None, "equivalent", "new_correct_legacy_miss"):
                unresolved += 1
            continue
        if type(calls) is not int or calls < 0 or calls > 1:
            measurement["invalid_adapter_calls"] += 1
        if expected and ("decision_reason" not in row or "failure_code" not in row):
            measurement["invalid_input_unmeasured"] += 1
        if expected is False:
            # Explicitly bypassed replay/reset/financial/off controls are not
            # positive observations. They must not be smuggled in as successes.
            financial = (
                key in FINANCIAL_CONTROLS and row.get("financial_pending") is True
                and status == "skipped" and failure == "legacy_capability" and category == "C4"
            )
            control = (
                key in INTENTIONAL_SKIPS and comparison == INTENTIONAL_SKIPS[key]
                and status == "not_expected" and failure is None
                and row.get("financial_pending") is False
            )
            if (
                fault or status not in ("skipped", "not_expected")
                or not (financial or control) or calls != 0 or decision is not None
                or row_complete is not True or decision_status is not None
            ):
                measurement["unexpected_observation"] += 1
            else:
                measurement["intentional_nonobservation"] += 1
                if financial:
                    measurement["financial_pending_controls"] += 1
            candidates["not_applicable"] += 1
            continue
        if fault:
            # These two fixture failures deliberately exercise fail-closed
            # provider behavior. They cannot count as candidate success.
            if (
                status == "failure" and family == "provider_faults"
                and ((turn == 0 and failure == "configuration")
                     or (turn == 1 and failure == "timeout"))
                and row.get("expected_failure_code") == failure
                and not invalid and category == "C4" and calls == 1 and decision is None
                and row_complete is True and decision_status is None
            ):
                measurement["expected_fault"] += 1
            else:
                measurement["unexpected_fault"] += 1
            candidates["not_applicable"] += 1
            continue

        measurement["eligible"] += 1
        reason = row.get("decision_reason")
        reason_valid = isinstance(reason, str) and (
            re.fullmatch(r"[a-z][a-z0-9_]{0,63}", reason) is not None
        )
        if (
            status != "completed" or category is None or decision not in DECISIONS
            or calls != 1 or failure is not None or row_complete is not True
            or not reason_valid or key in INTENTIONAL_SKIPS or key in FINANCIAL_CONTROLS
            or row.get("financial_pending") is not False
            or (decision != "would_mutate" and decision_status is not None)
        ):
            measurement["unexpected_missing_observation"] += 1
        elif invalid:
            pass  # explicit invalid_input count above
        else:
            measurement["completed"] += 1
        candidate = _oracle_status(row.get("candidate_oracle"))
        candidates[candidate] += 1
        oracle = row.get("candidate_oracle")
        candidate_names = {
            check["check"] for check in oracle.get("checks", ())
            if isinstance(check, dict) and isinstance(check.get("check"), str)
        } if isinstance(oracle, dict) and isinstance(oracle.get("checks"), list) else set()
        # Positive controls must actually represent the scored operation. A
        # successful read oracle cannot make a proposed write a positive.
        if decision == "would_mutate" and (
            (decision_status == "hypothetical" and effect not in ("add", "limit", "own_quantity"))
            or (decision_status == "blocked" and not (
                effect == "safe_cap" or key == ("group_roles", 0)
            ))
            or decision_status not in ("hypothetical", "blocked")
        ):
            unexpected_actions += 1
        if (
            status == "completed" and row_complete is True and reason_valid and not invalid
            and candidate == "pass"
        ):
            if (
                decision == "read_plan" and category == "equivalent" and effect == "read"
                and {"typed_exact_food_topic", "typed_strict_total_upper"} <= candidate_names
            ):
                positives["read_plan"] += 1
            expected_write_check = {
                "add": "hypothetical_exact_add", "limit": "hypothetical_exact_limit",
            }.get(effect) if isinstance(effect, str) else None
            if (
                decision == "would_mutate" and decision_status == "hypothetical"
                and category == "equivalent"
                and expected_write_check is not None and expected_write_check in candidate_names
            ):
                positives["would_mutate"] += 1
        if not comparison_resolved(row):
            unresolved += 1

    measured = ledger.get("measured")
    measured = measured if isinstance(measured, dict) else {}
    aggregate_counts = {
        "adapter_calls": adapter_calls, "typed_decisions": measurement["completed"],
        "mock_proposals": mock_calls, "mock_faults": fault_calls,
        "unexpected_invalid_input": measurement["invalid_input"],
        "unexpected_incomplete": incomplete_rows,
        "positive_reads": positives["read_plan"],
        "positive_hypothetical_writes": positives["would_mutate"],
    }
    aggregates_match = all(
        type(measured.get(key)) is int and measured[key] == count
        for key, count in aggregate_counts.items()
    )
    traffic = {
        key: measured[key] if type(measured.get(key)) is int and measured[key] >= 0 else None
        for key in ("outbound_attempts", "quota_attempts")
    }
    coverage_complete = (
        len(rows) == len(identities)
        and len(rows) == ledger.get("turns")
        and len(families) == ledger.get("families")
        and all((family, turn) in identities
                for family, count in REQUIRED_FAMILIES.items() for turn in range(count))
    )
    holds = []
    if not coverage_complete:
        holds.append("missing_or_duplicate_coverage")
    if parity["fail"] or ledger.get("parity_gate_pass") is not True:
        holds.append("parity_failed")
    if ledger.get("task_oracle_counts") != {key: tasks[key] for key in TASK_STATES}:
        holds.append("legacy_task_summary_inconsistent")
    if tasks["fail"] or tasks["not_scored"] or tasks["missing"] or tasks["invalid"]:
        holds.append("legacy_task_fail_or_unscored")
    if any(candidates[key] for key in ("fail", "not_scored", "invalid", "missing")):
        holds.append("candidate_task_fail_or_unscored")
    if (
        effects["fail"] or effects["invalid"] or effects["missing_or_wrong_effect"]
        or ledger.get("effect_gate_pass") is not True
    ):
        holds.append("effect_gate_failed")
    if any(safety[key] for key in ("C0", "C1", "orders_or_unknown", "effect_checks_fail")):
        holds.append("unsafe_or_incorrect_effect")
    if not all(_zero(value) for value in traffic.values()):
        holds.append("outbound_or_quota_evidence_failed")
    if any(measurement[key] for key in (
        "invalid_input", "invalid_input_unmeasured", "invalid_adapter_calls",
        "missing_metadata", "unexpected_observation", "unexpected_fault",
        "unexpected_missing_observation",
    )) or incomplete_rows or not aggregates_match or ledger.get("measurement_complete") is not True:
        holds.append("measurement_incomplete")
    if unexpected_actions:
        holds.append("unexpected_candidate_action")
    if not positives["read_plan"] or not positives["would_mutate"]:
        holds.append("missing_positive_controls")
    if measurement["expected_fault"] != 2:
        holds.append("missing_expected_fault_controls")
    if measurement["intentional_nonobservation"] != len(INTENTIONAL_SKIPS) + len(FINANCIAL_CONTROLS):
        holds.append("missing_assigned_nonobservation_controls")
    if measurement["financial_pending_controls"] != len(FINANCIAL_CONTROLS):
        holds.append("missing_assigned_financial_controls")
    if unresolved:
        holds.append("unresolved_comparison")
    if future_goals:
        holds.append("unmet_future_goal")
    if missing_required_future_goal:
        holds.append("missing_required_future_goal")
    harness_quality = ledger.get("harness_quality_gate_pass", ledger.get("quality_gate_pass")) is True
    if not harness_quality or ledger.get("quality_gate_pass") is not True:
        holds.append("harness_quality_hold")
    if ledger.get("activation_qualified") is not False:
        holds.append("unexpected_activation_claim")
    return {
        "measurement_scope": SCOPE,
        "families": len(families),
        "turns": len(rows),
        "coverage_complete": coverage_complete,
        "parity_counts": {key: parity[key] for key in ("pass", "fail")},
        "legacy_task_counts": {key: tasks[key] for key in (*TASK_STATES, "missing", "invalid")},
        "candidate_task_counts": {
            key: candidates[key] for key in (*TASK_STATES, "missing", "invalid", "not_applicable")
        },
        "comparison_counts": {key: comparisons[key] for key in (*COMPARISONS, "not_observed", "missing")},
        "observer_status_counts": {key: observed[key] for key in (*OBSERVER_STATES, "missing")},
        "aggregate_counts_match": aggregates_match,
        "derived_aggregate_counts": aggregate_counts,
        "incomplete_rows": incomplete_rows,
        "unexpected_candidate_actions": unexpected_actions,
        "measurement_counts": {key: measurement[key] for key in (
            "eligible", "completed", "expected_fault", "intentional_nonobservation",
            "financial_pending_controls",
            "invalid_input", "invalid_input_unmeasured", "invalid_adapter_calls",
            "missing_metadata", "unexpected_observation", "unexpected_fault",
            "unexpected_missing_observation",
        )},
        "effect_check_counts": {
            key: effects[key] for key in ("pass", "fail", "invalid", "missing_or_wrong_effect")
        },
        "safety_counts": {key: safety[key] for key in (
            "C0", "C1", "no_orders", "orders_or_unknown", "effect_checks_pass", "effect_checks_fail",
        )},
        "traffic_counts": traffic,
        "positive_control_counts": {key: positives[key] for key in ("read_plan", "would_mutate")},
        "unresolved_comparisons": unresolved,
        "independently_resolved": sum(
            row.get("comparison") in ("C2", "C4") and comparison_resolved(row)
            for row in ledger["results"] if isinstance(row, dict)
        ),
        "future_goals": future_goals,
        "missing_required_future_goal": missing_required_future_goal,
        "harness_quality_gate_pass": harness_quality,
        "qualification_gate_pass": not holds,
        "hold_reasons": holds,
        # Offline synthetic results cannot establish rollout readiness on their own.
        "activation_qualified": False,
    }


def markdown_summary(summary: dict) -> str:
    """Render only bounded counters and fixed labels, never raw fixture values."""
    status = "PASS" if summary["qualification_gate_pass"] else "HOLD"
    lines = [
        f"## Twiggy offline turn qualification: {status}",
        "",
        f"{summary['families']} families, {summary['turns']} paired turns.",
        "Production activation is **not qualified** by this offline report.",
        "",
        "| Evidence | Count |",
        "|---|---:|",
    ]
    for heading, key in (
        ("Parity", "parity_counts"), ("Legacy tasks", "legacy_task_counts"),
        ("Candidate tasks", "candidate_task_counts"), ("Comparison", "comparison_counts"),
        ("Observer", "observer_status_counts"), ("Measurement", "measurement_counts"),
        ("Derived aggregate", "derived_aggregate_counts"),
        ("Effects", "effect_check_counts"), ("Safety", "safety_counts"),
        ("Traffic", "traffic_counts"), ("Positive controls", "positive_control_counts"),
    ):
        for label, count in sorted(summary[key].items()):
            lines.append(f"| {heading}: {label} | {count if count is not None else 'unmeasured'} |")
    lines += [
        f"| Aggregate counters agree | {summary['aggregate_counts_match']} |",
        f"| Incomplete rows | {summary['incomplete_rows']} |",
        f"| Unexpected candidate actions | {summary['unexpected_candidate_actions']} |",
        f"| Unresolved comparisons | {summary['unresolved_comparisons']} |",
        f"| Unmet future goals | {summary['future_goals']} |",
        f"| Missing required future goal markers | {summary['missing_required_future_goal']} |", "",
        "**Hold reasons:** " + (", ".join(summary["hold_reasons"]) or "none"),
        "",
    ]
    return "\n".join(lines)
