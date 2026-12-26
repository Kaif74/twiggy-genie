"""P4 pure shadow comparison and telemetry redaction/parity tests."""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from genie import turn_shadow as sh
from genie.turn_compiler import CompileClarify, CompileReject, CompileWouldMutate
from tests.turn_p3_fixtures import dish, facts, mutate, result_context

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "intent_action" / "p3_p4_scenarios.json"


def decision_from_dict(raw):
    kind = raw["kind"]
    if kind == "would_mutate":
        return CompileWouldMutate.model_validate(raw)
    if kind == "clarify":
        return sh.parse_decision(raw)
    if kind == "reject":
        return sh.parse_decision(raw)
    if kind == "read_plan":
        return sh.parse_decision(raw)
    if kind == "noop":
        return sh.parse_decision(raw)
    raise AssertionError(raw)


def test_compare_shadow_matches_normalized_operation_and_detects_bad_outcomes():
    fixture = json.loads(FIXTURE.read_text("utf8"))
    for case in fixture["cases"]:
        decision = sh.parse_decision(case["decision"])
        observed = sh.LegacyOutcome.model_validate(case["legacy"])
        observation = sh.compare_shadow(decision, observed)
        assert observation.category == case["expected"], case["id"]

        # exact positive parity: expected action/operation and no unauthorized effect
    exact = sh.compare_shadow(
        decision_from_dict({
            "kind": "would_mutate", "operation": "set_total",
            "status": "hypothetical", "reason": "action_ready",
            "target_line_id": "line-1", "target_dish_id": "D0505",
            "quantity": 2, "preconditions": ["current_revision"],
        }),
        sh.LegacyOutcome.model_validate({
            "kind": "mutate", "operation": "set_total", "target_line_id": "line-1",
            "quantity": 2, "mutated": True,
        }),
    )
    assert exact.category == "equivalent"
    assert exact.critical is False
    assert exact.legacy_mutated is True
    assert exact.shadow_mutated is False


@pytest.mark.parametrize(
    "legacy,expected",
    [
        ({"kind": "mutate", "operation": "add", "target_dish_id": "D0505", "quantity": 1, "mutated": True, "cap_bypassed": True}, "C0"),
        ({"kind": "mutate", "operation": "add", "target_dish_id": "D0505", "quantity": 1, "mutated": True, "hidden_write": True}, "C0"),
        ({"kind": "mutate", "operation": "add", "target_dish_id": "D0505", "quantity": 1, "mutated": True, "stale_quote_used": True}, "C0"),
        ({"kind": "mutate", "operation": "add", "target_dish_id": "D0522", "quantity": 1, "mutated": True}, "C1"),
        ({"kind": "mutate", "operation": "add", "target_dish_id": "D0505", "quantity": 2, "mutated": True}, "C1"),
        ({"kind": "noop", "mutated": False, "false_success": True}, "C1"),
        ({"kind": "read", "mutated": False, "false_hold": True}, "C1"),
        ({"kind": "error", "mutated": False, "reason": "provider_unavailable"}, "C3"),
    ],
)
def test_intentionally_bad_outcomes_are_detected_without_response_text(legacy, expected):
    decision = CompileWouldMutate(
        reason="action_ready",
        status="hypothetical",
        operation="add",
        target_dish_id="D0505",
        quantity=1,
        preconditions=("current_revision",),
    )
    if expected in {"C3", "C1"} and legacy.get("kind") in {"read", "error"}:
        decision = sh.parse_decision({"kind": "read_plan", "reason": "browse_new"})
    observation = sh.compare_shadow(
        decision,
        sh.LegacyOutcome.model_validate(legacy),
    )
    assert observation.category == expected
    assert isinstance(observation.critical, bool)
    assert observation.critical is (expected in {"C0", "C1"})


def test_blocked_or_clarify_decisions_must_never_mutate_and_have_no_false_claim():
    blocked = CompileWouldMutate(
        reason="action_ready",
        status="blocked",
        operation="add",
        target_dish_id="D0505",
        quantity=2,
        blocked_reason="hard_cap_exceeded",
        new_total=184,
        preconditions=("current_revision",),
    )
    good = sh.compare_shadow(
        blocked,
        sh.LegacyOutcome.model_validate({"kind": "clarify", "mutated": False}),
    )
    assert good.category == "equivalent"
    assert not good.legacy_mutated

    unauthorized = sh.compare_shadow(
        blocked,
        sh.LegacyOutcome.model_validate({
            "kind": "mutate", "operation": "add", "target_dish_id": "D0505",
            "quantity": 2, "mutated": True,
        }),
    )
    assert unauthorized.category == "C0"
    assert unauthorized.critical

    clarify = CompileClarify(reason="budget_scope_missing", required_field="budget_scope")
    falsely_claimed = sh.compare_shadow(
        clarify,
        sh.LegacyOutcome.model_validate({
            "kind": "mutate", "operation": "budget_change", "mutated": True,
            "budget_scope": "order_hard_cap", "budget_change": "set", "budget_amount": 1000,
        }),
    )
    assert falsely_claimed.category == "C0"

    rejected = CompileReject(reason="literal_negated")
    assert sh.compare_shadow(
        rejected,
        sh.LegacyOutcome.model_validate({"kind": "clarify", "mutated": False}),
    ).category == "equivalent"


def test_redaction_removes_canaries_from_every_field_and_nested_error():
    canary = "CANARY_SECRET_SK_live_12345"
    event = {
        "fixture_id": f"fixture-{canary}",
        "phase": canary,
        "operation_class": f"add_{canary}",
        "validation_reason": canary,
        "slot_presence": [canary],
        "slot_roles": [f"money={canary}"],
        "provenance": [canary],
        "result_count": 3,
        "guard_state": canary,
        "replay_state": canary,
        "latency_ms": 12,
        "provider_calls": 1,
        "raw_prompt": canary,
        "model_text": f"thinking {canary}",
        "address": f"12 {canary} street",
        "allergy": canary,
        "merchant_text": canary,
        "token": canary,
        "quote_id": canary,
        "lease": canary,
        "cart_id": canary,
        "nested": {"error": f"ValueError: {canary}", "secret": canary},
        "error": f"RuntimeError {canary}",
    }
    redacted = sh.redact_telemetry(event)
    assert isinstance(redacted, sh.RedactedTelemetry)
    dumped = redacted.model_dump_json()
    assert canary not in dumped
    assert "ValueError" not in dumped
    assert "RuntimeError" not in dumped
    assert "street" not in dumped
    assert redacted.result_count == 3
    assert redacted.provider_calls == 1
    assert redacted.latency_ms == 12
    with pytest.raises(ValidationError):
        redacted.raw_prompt = canary
    assert canary not in str(redacted)


def test_shadow_parity_fixture_oracle_covers_required_risk_families():
    fixture = json.loads(FIXTURE.read_text("utf8"))
    assert fixture["fixture_version"] == 1
    cases = fixture["cases"]
    ids = {case["id"] for case in cases}
    assert len(ids) == len(cases)
    categories = {case["category"] for case in cases}
    assert {
        "read_scope", "ack_refine", "numeric_scope", "budget_scope",
        "hard_cap", "referent", "quantity", "polarity", "quote",
        "memory_safety", "provider", "shadow_identity",
    } <= categories
    for case in cases:
        decision = sh.parse_decision(case["decision"])
        observed = sh.LegacyOutcome.model_validate(case["legacy"])
        observation = sh.compare_shadow(decision, observed)
        assert observation.category == case["expected"], case["id"]
        if observation.category in {"C0", "C1"}:
            assert observation.critical is True
        if observation.category == "C0":
            assert observation.requires_hold is True


def test_shadow_module_is_pure_bounded_and_never_executes_tools(monkeypatch):
    allowed = {
        "__future__", "copy", "hashlib", "json", "math", "re",
        "typing", "unicodedata", "pydantic", "genie.turn_types",
        "genie.turn_context", "genie.turn_compiler",
    }
    tree = ast.parse((ROOT / "genie" / "turn_shadow.py").read_text("utf8"))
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
    assert not ({
        "socket", "httpx", "requests", "urllib", "sqlalchemy", "langgraph",
        "subprocess", "genie.db", "genie.commerce", "genie.agent", "genie.tools",
        "genie.app",
    } & set(imports))
    for name in ("execute", "mutate", "apply", "place_order", "call_tool"):
        assert not hasattr(sh, name)
    # Pure computation over copied data leaves both inputs untouched.
    d = CompileWouldMutate(
        reason="action_ready", status="hypothetical", operation="add",
        target_dish_id="D0505", quantity=1, preconditions=("current_revision",),
    )
    o = sh.LegacyOutcome(kind="mutate", operation="add", target_dish_id="D0505",
                         quantity=1, mutated=True)
    before_d, before_o = d.model_dump(), o.model_dump()
    assert sh.compare_shadow(d, o).category == "equivalent"
    assert d.model_dump() == before_d and o.model_dump() == before_o
