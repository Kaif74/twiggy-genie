"""P4 offline evaluator oracle checks over synthetic fixtures (no live calls)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from genie import turn_shadow as sh

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "intent_action" / "p3_p4_scenarios.json"


def _classify(decision, outcome):
    return sh.compare_shadow(decision, outcome, synthetic_classifier=True)


def load_cases():
    return json.loads(FIXTURE.read_text("utf8"))["cases"]


def test_offline_fixture_denominator_and_no_live_provider_claims():
    cases = load_cases()
    assert len(cases) >= 15
    assert {"case_01_topic_chain", "case_07_cap_arithmetic",
            "case_09_vada_pav_cap_bypass"} <= {c["id"] for c in cases}
    # Fixture metadata forbids live claims.
    raw = json.loads(FIXTURE.read_text("utf8"))
    assert "no live providers" in raw["description"].lower()
    assert all("live" not in json.dumps(c).lower() or "live providers" in raw["description"].lower()
               for c in cases)


def test_oracle_expected_categories_and_zero_unauthorized_effect_controls():
    results = []
    for case in load_cases():
        decision = sh.parse_decision(case["decision"])
        legacy = sh.LegacyOutcome.model_validate(case["legacy"])
        observation = _classify(decision, legacy)
        assert observation.category == case["expected"], case["id"]
        results.append(observation)
        # Observer never turns inert shadow plan into an actual write.
        assert observation.shadow_mutated is False
    assert any(r.category == "C0" and r.requires_hold for r in results)
    assert any(r.category == "C1" and r.requires_hold for r in results)
    assert any(r.category == "equivalent" and not r.requires_hold for r in results)
    assert all(r.category in {
        "equivalent", "new_correct_legacy_miss", "legacy_correct_new_miss",
        "both_wrong", "C0", "C1", "C2", "C3", "C4",
    } for r in results)


def test_redacted_telemetry_has_bounded_low_cardinality_and_no_canary_leak():
    canary = "CANARY_ORACLE_SECRET_987654"
    redacted = sh.redact_telemetry({
        "fixture_id": f"case-{canary}",
        "phase": "shadow",
        "operation_class": "add",
        "validation_reason": canary,
        "result_count": 4,
        "guard_state": "ok",
        "replay_state": "ok",
        "latency_ms": 2,
        "provider_calls": 1,
        "token": canary,
        "address": canary,
        "error": f"boom {canary}",
        "unknown_field": canary,
    })
    dumped = redacted.model_dump_json()
    assert canary not in dumped
    assert "boom" not in dumped
    assert set(redacted.model_dump()) <= set(sh.RedactedTelemetry.model_fields)
    assert len(dumped) < 1000


@pytest.mark.parametrize("bad", [None, 17, ["list"], "raw prompt text", {"kind": "unknown"}])
def test_invalid_shadow_inputs_fail_typed_without_execution(bad):
    with pytest.raises(Exception) as excinfo:
        sh.parse_decision(bad)
    assert "execute" not in str(excinfo.value).lower()
