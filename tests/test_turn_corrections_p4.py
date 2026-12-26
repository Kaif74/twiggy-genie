"""Consolidated P4 comparison, redaction and executable runner regressions."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from genie import turn_compiler as cp
from genie import turn_scenarios
from genie import turn_shadow as sh

ROOT = Path(__file__).resolve().parents[1]


def _classify(decision, outcome):
    return sh.compare_shadow(decision, outcome, synthetic_classifier=True)


@pytest.mark.parametrize(
    "legacy",
    [
        {"kind": "noop", "cart_revision_before": 1, "cart_revision_after": 2},
        {"kind": "noop", "quote_created": True},
        {"kind": "noop", "challenge_created": True},
    ],
)
def test_non_mutating_decision_cannot_hide_side_effects(legacy):
    observation = _classify(cp.CompileNoop(reason="acknowledged"), legacy)
    assert observation.requires_hold
    assert observation.category in ("C0", "C1")


def test_invalid_decision_and_malformed_legacy_are_c4_not_equivalent():
    assert _classify({}, {"kind": "reject"}).category == "C4"
    assert _classify(
        cp.CompileNoop(reason="acknowledged"), {"kind": "junk"}
    ).category == "C4"


def test_missing_oracle_is_c4_and_present_oracle_authorizes_miss():
    decision = cp.CompileWouldMutate(
        reason="action_ready",
        status="hypothetical",
        operation="add",
        target_dish_id="D0505",
        quantity=1,
        preconditions=("current_revision",),
    )
    missing = _classify(decision, {"kind": "noop"})
    assert missing.category == "C4"
    assert missing.correctness == "unknown"
    oracle = _classify(
        decision,
        {
            "kind": "noop", "oracle_available": True, "expected_kind": "mutate",
            "expected_operation": "add", "expected_target_dish_id": "D0505",
            "expected_quantity": 1,
        },
    )
    assert oracle.category == "new_correct_legacy_miss"
    assert oracle.correctness == "correct"


@pytest.mark.parametrize("flag", ["false_success", "false_hold"])
def test_false_claim_overrides_matching_mutation(flag):
    decision = cp.CompileWouldMutate(
        reason="action_ready",
        status="hypothetical",
        operation="add",
        target_dish_id="D0505",
        quantity=1,
        preconditions=("current_revision",),
    )
    observation = _classify(
        decision,
        {
            "kind": "mutate", "operation": "add", "target_dish_id": "D0505",
            "mutated": True, "quantity": 1, flag: True,
        },
    )
    assert observation.requires_hold
    assert observation.category in ("C0", "C1")


def test_reason_cannot_become_free_form_operation_class_and_surrogates_are_safe():
    observation = _classify(
        cp.CompileNoop(reason="canary_private_label"), {"kind": "noop"}
    )
    assert "canary" not in observation.operation_class
    redacted = sh.redact_telemetry({"fixture_id": "\ud800"})
    assert "\ud800" not in redacted.fixture_id
    assert redacted.fixture_id.startswith("obs_")


def test_telemetry_construction_is_closed_and_rejects_canaries():
    canary = "CANARY_SECRET_SK_live_12345"
    redacted = sh.redact_telemetry({
        "fixture_id": f"fixture-{canary}",
        "phase": canary,
        "operation_class": f"add_{canary}",
        "validation_reason": canary,
        "slot_presence": [canary],
        "slot_roles": [f"money={canary}"],
        "provenance": [canary],
        "category": canary,
        "guard_state": canary,
        "replay_state": canary,
        "token": canary,
        "address": canary,
        "error": canary,
    })
    dumped = redacted.model_dump_json()
    assert canary not in dumped
    assert redacted.operation_class == "unknown"
    assert redacted.validation_reason == "other"
    for field, value in (
        ("fixture_id", "canary"),
        ("operation_class", "canary"),
        ("validation_reason", "canary"),
        ("category", "canary"),
    ):
        kwargs = {
            "fixture_id": "obs_unknown",
            "operation_class": "unknown",
            "validation_reason": "other",
        }
        kwargs[field] = value
        with pytest.raises(ValidationError):
            sh.RedactedTelemetry(**kwargs)


def test_executable_runner_emits_zero_live_ledger_and_is_deterministic():
    guard = type("Guard", (), {"attempts": 0, "changes": 0})()
    first = turn_scenarios.run_scenario_suite(
        seed=20261227, outbound_guard=guard, quota_guard=guard
    )
    second = turn_scenarios.run_scenario_suite(
        seed=20261227, outbound_guard=guard, quota_guard=guard
    )
    assert first["run_id"] == second["run_id"]
    assert first["suite_hash"] == second["suite_hash"]
    assert first["mode"] == "offline_zero_live"
    assert all(item["passed"] for item in first["results"])
    assert all(not item["observer_mutated"] for item in first["results"])
    assert first["measured"]["attempted_outbound_calls"] == 0
    assert first["measured"]["quota_changes"] == 0
    assert first["measured"]["provider_calls"] == 0
    assert first["measured"]["live_model_calls"] == 0
    assert first["measured"]["adapter_calls"] > 0
    assert first["measured"]["cost_usd"] == 0.0
    assert "attempted_outbound_calls" not in first["metadata"]
    output = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "turn_scenario_runner.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert output.returncode == 0, output.stderr
    ledger = json.loads(output.stdout)
    assert ledger["measured"]["attempted_outbound_calls"] == 0
    assert ledger["measured"]["live_model_calls"] == 0
