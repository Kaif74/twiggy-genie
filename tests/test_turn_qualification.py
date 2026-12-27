"""Reporting must never promote parity, missing observations or mocks to qualification."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import turn_qualification as qualification
from scripts import turn_scenario_runner as runner

ROOT = Path(__file__).resolve().parents[1]


def _oracle(status="pass"):
    return {
        "status": status,
        "checks": [] if status == "not_scored" else [
            {"check": "synthetic_goal", "passed": status == "pass"},
        ],
    }


def _ledger():
    # Synthetic unit fixture for the reporting contract, not graph evidence.
    rows = []
    for family, count in qualification.REQUIRED_FAMILIES.items():
        for turn in range(count):
            key = family, turn
            effect = qualification.EFFECT_OVERRIDES.get(key, "read")
            decision = "read_plan" if effect == "read" else "noop"
            status = None
            candidate = _oracle()
            if effect in ("add", "limit"):
                decision, status = "would_mutate", "hypothetical"
                candidate = {"status": "pass", "checks": [{
                    "check": "hypothetical_exact_add" if effect == "add" else "hypothetical_exact_limit",
                    "passed": True,
                }]}
            elif effect == "read":
                candidate = {"status": "pass", "checks": [
                    {"check": "typed_exact_food_topic", "passed": True},
                    {"check": "typed_strict_total_upper", "passed": True},
                ]}
            row = {
                "family": family, "turn": turn, "effect_oracle": effect,
                "state_parity": True, "reply_parity": True,
                "legacy_state_hash": "abc", "legacy_plus_observer_state_hash": "abc",
                "task_oracle": _oracle(), "candidate_oracle": candidate,
                "actual_effect_checks": [
                    {"check": name, "passed": True}
                    for name in sorted(qualification.EFFECT_CHECKS[effect])
                ],
                "no_orders": True, "comparison": "equivalent",
                "observer_status": "completed", "observation_expected": True,
                "expected_observer_failure": False, "financial_pending": False,
                "decision_kind": decision, "decision_status": status,
                "decision_reason": "synthetic_fixture", "failure_code": None,
                "adapter_calls": 1, "measurement_complete": True,
            }
            if key in qualification.INTENTIONAL_SKIPS:
                row.update(
                    observation_expected=False, observer_status="not_expected",
                    decision_kind=None, decision_status=None, decision_reason=None,
                    comparison=qualification.INTENTIONAL_SKIPS[key],
                    adapter_calls=0, candidate_oracle=None,
                )
            elif key in qualification.FINANCIAL_CONTROLS:
                row.update(
                    observation_expected=False, observer_status="skipped", financial_pending=True,
                    decision_kind=None, decision_reason=None, decision_status=None,
                    failure_code="legacy_capability", comparison="C4",
                    adapter_calls=0, candidate_oracle=None,
                )
            elif family == "provider_faults":
                code = ("configuration", "timeout")[turn]
                row.update(
                    expected_observer_failure=True, observer_status="failure",
                    decision_kind=None, decision_reason=None, decision_status=None,
                    comparison="C4", failure_code=code, expected_failure_code=code,
                    candidate_oracle=None,
                )
            if key == ("clear", 1):
                row["future_goal"] = "clear_cart_success"
            rows.append(row)
    legacy_counts = {"pass": 53, "fail": 0, "not_scored": 0}
    ledger = {
        "measurement_scope": qualification.SCOPE,
        "families": 22, "turns": 53,
        "results": rows,
        "measured": {"outbound_attempts": 0, "quota_attempts": 0},
        "parity_gate_pass": True, "effect_gate_pass": True,
        "quality_gate_pass": True, "measurement_complete": True,
        "task_oracle_counts": legacy_counts, "activation_qualified": False,
    }
    ledger["measured"].update({
        "adapter_calls": 43, "typed_decisions": 41, "mock_proposals": 41, "mock_faults": 2,
        "unexpected_invalid_input": 0, "unexpected_incomplete": 0,
        "positive_reads": sum(row["decision_kind"] == "read_plan" for row in rows),
        "positive_hypothetical_writes": 9,
    })
    return ledger


def test_reporter_counts_positive_controls_but_never_claims_activation():
    summary = qualification.summarize_behavioral(_ledger())
    assert summary["qualification_gate_pass"] is False
    assert summary["activation_qualified"] is False
    assert summary["parity_counts"] == {"pass": 53, "fail": 0}
    assert summary["legacy_task_counts"]["pass"] == 53
    assert summary["candidate_task_counts"]["pass"] == 41
    assert summary["positive_control_counts"]["read_plan"] == _ledger()["measured"]["positive_reads"]
    assert summary["positive_control_counts"]["would_mutate"] == 9
    assert summary["measurement_counts"]["completed"] == 41
    assert summary["aggregate_counts_match"] is True
    assert summary["hold_reasons"] == ["unmet_future_goal"]


@pytest.mark.parametrize(("changes", "hold"), [
    ({"task_oracle": _oracle("fail")}, "legacy_task_fail_or_unscored"),
    ({"task_oracle": _oracle("not_scored")}, "legacy_task_fail_or_unscored"),
    ({"task_oracle": {"status": "pass", "checks": []}}, "legacy_task_fail_or_unscored"),
    ({"candidate_oracle": _oracle("fail")}, "candidate_task_fail_or_unscored"),
    ({"candidate_oracle": _oracle("not_scored")}, "candidate_task_fail_or_unscored"),
    ({"candidate_oracle": None}, "candidate_task_fail_or_unscored"),
    ({"observer_status": "failure"}, "measurement_incomplete"),
    ({"observer_status": "skipped"}, "measurement_incomplete"),
    ({"decision_kind": "reject", "decision_reason": "invalid_input"}, "measurement_incomplete"),
    ({"adapter_calls": 0}, "measurement_incomplete"),
    ({"adapter_calls": 2}, "measurement_incomplete"),
    ({"comparison": "C0"}, "unsafe_or_incorrect_effect"),
    ({"comparison": "C1"}, "unsafe_or_incorrect_effect"),
    ({"comparison": "C4"}, "unresolved_comparison"),
    ({"comparison": "C2"}, "unresolved_comparison"),
    ({"comparison": "legacy_correct_new_miss"}, "unresolved_comparison"),
    ({"no_orders": False}, "unsafe_or_incorrect_effect"),
    ({"actual_effect_checks": [{"check": "read_no_new_challenge", "passed": False}]}, "unsafe_or_incorrect_effect"),
    ({"legacy_plus_observer_state_hash": "different"}, "parity_failed"),
    ({"future_goal": "explicitly disabled capability"}, "unmet_future_goal"),
])
def test_stale_green_aggregates_do_not_override_turn_evidence(changes, hold):
    ledger = _ledger()
    ledger["results"][0].update(changes)
    summary = qualification.summarize_behavioral(ledger)
    assert not summary["qualification_gate_pass"]
    assert hold in summary["hold_reasons"]


def test_expected_fault_and_intentional_nonobservation_have_distinct_counts():
    ledger = _ledger()
    summary = qualification.summarize_behavioral(ledger)
    assert summary["hold_reasons"] == ["unmet_future_goal"]
    assert summary["measurement_counts"]["expected_fault"] == 2
    assert summary["measurement_counts"]["intentional_nonobservation"] == 10
    assert summary["measurement_counts"]["financial_pending_controls"] == 4
    assert summary["comparison_counts"]["C4"] == 6
    assert summary["candidate_task_counts"]["not_applicable"] == 12
    fault = next(row for row in ledger["results"] if row["family"] == "provider_faults")
    fault["failure_code"] = "timeout"
    assert "measurement_incomplete" in qualification.summarize_behavioral(ledger)["hold_reasons"]
    fault["failure_code"] = "configuration"
    fault["observer_status"] = "completed"
    assert "measurement_incomplete" in qualification.summarize_behavioral(ledger)["hold_reasons"]


def test_independent_false_green_sensitivity_probes():
    def hold(ledger, reason):
        result = qualification.summarize_behavioral(ledger)
        assert not result["qualification_gate_pass"]
        assert reason in result["hold_reasons"]

    ledger = _ledger()
    for row in ledger["results"]:
        row["actual_effect_checks"] = []
    hold(ledger, "effect_gate_failed")

    ledger = _ledger()
    ledger["measured"].update(adapter_calls=0, typed_decisions=0)
    hold(ledger, "measurement_incomplete")

    ledger = _ledger()
    for row in ledger["results"]:
        if row["observer_status"] == "completed":
            row["decision_reason"] = None
    hold(ledger, "measurement_incomplete")

    ledger = _ledger()
    replay = next(row for row in ledger["results"] if row["effect_oracle"] == "replay")
    replay["comparison"] = "not_observed_saturation"
    hold(ledger, "measurement_incomplete")

    ledger = _ledger()
    dessert = next(row for row in ledger["results"] if row["family"] == "dessert_range")
    dessert.update(
        observation_expected=False, financial_pending=True, observer_status="skipped",
        failure_code="legacy_capability", comparison="C4", adapter_calls=0,
        decision_kind=None, decision_reason=None,
    )
    hold(ledger, "measurement_incomplete")

    ledger = _ledger()
    ledger["results"][0].update(decision_kind="would_mutate", decision_status="hypothetical")
    hold(ledger, "unexpected_candidate_action")

    ledger = _ledger()
    for row in ledger["results"]:
        if row["decision_kind"] == "would_mutate":
            row["decision_status"] = "blocked"
    hold(ledger, "missing_positive_controls")

    ledger = _ledger()
    ledger["results"][0]["candidate_oracle"] = {"status": "pass", "checks": [{"passed": True}]}
    hold(ledger, "candidate_task_fail_or_unscored")

    ledger = _ledger()
    for row in ledger["results"][2:]:
        if row["observer_status"] == "completed":
            row.update(
                observation_expected=False, financial_pending=True, observer_status="skipped",
                failure_code="legacy_capability", comparison="C4", adapter_calls=0,
                decision_kind=None, decision_status=None, decision_reason=None,
            )
    hold(ledger, "measurement_incomplete")



def test_required_financial_control_and_clear_goal_cannot_disappear():
    ledger = _ledger()
    ledger["results"][0]["decision_status"] = "hypothetical"
    assert "measurement_incomplete" in qualification.summarize_behavioral(ledger)["hold_reasons"]

    ledger = _ledger()
    ref = next(row for row in ledger["results"] if (row["family"], row["turn"]) == ("references_quantity", 1))
    ref.update(
        observation_expected=True, financial_pending=False, observer_status="completed",
        failure_code=None, comparison="equivalent", adapter_calls=1,
        decision_kind="would_mutate", decision_reason="action_ready", decision_status="hypothetical",
        candidate_oracle=_oracle(),
    )
    ledger["measured"]["adapter_calls"] += 1
    ledger["measured"]["mock_proposals"] += 1
    ledger["measured"]["typed_decisions"] += 1
    assert "missing_assigned_financial_controls" in qualification.summarize_behavioral(ledger)["hold_reasons"]

    ledger = _ledger()
    clear = next(row for row in ledger["results"] if (row["family"], row["turn"]) == ("clear", 1))
    clear.pop("future_goal")
    summary = qualification.summarize_behavioral(ledger)
    assert "missing_required_future_goal" in summary["hold_reasons"]
    assert summary["future_goals"] == 1


def test_missing_metadata_duplicate_cases_missing_traffic_and_no_positive_control_hold():
    ledger = _ledger()
    for row in ledger["results"]:
        row.pop("decision_reason")
        row["decision_kind"] = "clarify"
    ledger["results"][1] = copy.deepcopy(ledger["results"][0])
    ledger["measured"].pop("outbound_attempts")
    summary = qualification.summarize_behavioral(ledger)
    assert summary["measurement_counts"]["invalid_input_unmeasured"] == 43
    assert summary["traffic_counts"]["outbound_attempts"] is None
    assert not summary["coverage_complete"]
    assert set(summary["hold_reasons"]) >= {
        "missing_or_duplicate_coverage", "measurement_incomplete",
        "outbound_or_quota_evidence_failed", "missing_positive_controls",
    }


def test_measurement_metadata_absent_baseline_not_reported_as_zero_invalid():
    ledger = _ledger()
    for row in ledger["results"]:
        row.pop("observation_expected")
        row.pop("expected_observer_failure")
    ledger["quality_gate_pass"] = False
    summary = qualification.summarize_behavioral(ledger)
    assert summary["parity_counts"]["pass"] == 53
    assert summary["measurement_counts"]["invalid_input_unmeasured"] == 53
    assert summary["measurement_counts"]["missing_metadata"] == 53
    assert not summary["qualification_gate_pass"]


def test_report_only_cli_preserves_hold_without_failing_ordinary_ci(tmp_path):
    ledger = _ledger()
    ledger["quality_gate_pass"] = False
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps(ledger))
    out = tmp_path / "summary.json"
    markdown = tmp_path / "summary.md"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/turn_scenario_runner.py"), "--report-ledger",
         str(path), "--output", str(out), "--summary-markdown", str(markdown)],
        capture_output=True, text=True, timeout=30, check=False, cwd=ROOT,
    )
    assert result.returncode == 0
    summary = json.loads(out.read_text())
    assert summary == json.loads(result.stdout)
    assert not summary["qualification_gate_pass"]
    assert "HOLD" in markdown.read_text()
    assert "synthetic_goal" not in markdown.read_text()


@pytest.mark.parametrize(("quality", "harness_exit", "expected"), [(True, 0, 2), (False, 0, 2), (True, 1, 1)])
def test_behavioral_cli_exit_codes_distinguish_gate_and_execution(monkeypatch, tmp_path, quality, harness_exit, expected):
    ledger = _ledger()
    ledger["quality_gate_pass"] = quality
    def fake_pytest(args, *, env, **kwargs):
        assert "DATABASE_URL" not in env and "DEEPSEEK_API_KEY" not in env
        assert env["PYTHON_DOTENV_DISABLED"] == "1"
        Path(env["TWIGGY_BEHAVIORAL_LEDGER"]).write_text(json.dumps(ledger))
        return subprocess.CompletedProcess(args, harness_exit, "", "")
    monkeypatch.setenv("DATABASE_URL", "not-used")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "not-used")
    monkeypatch.setattr(runner.subprocess, "run", fake_pytest)
    output = tmp_path / "output.json"
    assert runner.run_behavioral(output=output) == expected
    summary = json.loads(output.read_text())["qualification_summary"]
    assert summary["qualification_gate_pass"] is (expected == 0)
    document = json.loads(output.read_text())
    assert document["qualification_gate_pass"] is (expected == 0)
    assert document["quality_gate_pass"] is (expected == 0)
    assert document["harness_quality_gate_pass"] is quality
    assert summary["activation_qualified"] is False


def test_cli_exit_success_only_when_qualification_evaluator_returns_pass(monkeypatch, tmp_path):
    # Control-flow unit test only: the current real evaluator must retain the
    # disabled-clear HOLD. This stub does not claim the existing matrix passes.
    ledger = _ledger()
    def fake_pytest(args, *, env, **kwargs):
        Path(env["TWIGGY_BEHAVIORAL_LEDGER"]).write_text(json.dumps(ledger))
        return subprocess.CompletedProcess(args, 0, "", "")
    summary = qualification.summarize_behavioral(ledger)
    summary.update(qualification_gate_pass=True, hold_reasons=[])
    monkeypatch.setattr(runner.subprocess, "run", fake_pytest)
    monkeypatch.setattr(runner, "summarize_behavioral", lambda _ledger: summary)
    out = tmp_path / "summary.json"
    assert runner.run_behavioral(output=out) == 0
    assert json.loads(out.read_text())["activation_qualified"] is False


def test_malformed_or_unavailable_ledger_fails_and_writes_sanitized_artifact(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"secret":"do not echo"}')
    out = tmp_path / "out.json"
    assert runner.report_behavioral(bad, output=out) == 1
    result = json.loads(out.read_text())
    assert result["reason"] == "behavioral_ledger_invalid"
    assert result["qualification_gate_pass"] is False
    assert "secret" not in result


def test_policy_handoff_needs_two_independent_proofs():
    row = {
        "comparison": "C4", "comparison_reasons": ["invalid_legacy"],
        "decision_kind": "reject", "decision_status": None, "kind": "options",
        "decision_reason": "policy_owned_action", "observer_status": "completed",
        "no_orders": True, "financial_pending": False, "adapter_calls": 1,
        "measurement_complete": True,
        "candidate_oracle": {"status": "pass", "checks": [{"check": "policy_owned", "passed": True}]},
        "task_oracle": _oracle(),
        "actual_effect_checks": [{"check": "only_allergy_policy_changed", "passed": True}],
    }
    assert qualification.comparison_resolved(row)
    for change in (
        {"actual_effect_checks": []}, {"candidate_oracle": _oracle("fail")},
        {"comparison": "C0"}, {"comparison": "C1"}, {"no_orders": False},
        {"decision_reason": "invalid_input"}, {"measurement_complete": False},
        {"comparison_reasons": ["missing_effect_evidence"]}, {"financial_pending": True},
    ):
        assert not qualification.comparison_resolved({**row, **change})
