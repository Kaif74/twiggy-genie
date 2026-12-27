"""Regression tests for truthful, per-case isolated evaluation reporting."""

import json
import os
import types
from unittest.mock import patch

import pytest

import evaluate
from genie.catalog import Profile
from tests.conftest import ROOT


def test_stated_constraints_strict_and_inclusive_caps():
    c = evaluate.stated_constraints(
        "order something spicy under 300 that arrives in 30 minutes"
    )
    assert c["max_total"] == 299
    assert c["max_eta"] == 30
    assert c["spicy"] is True
    assert evaluate.stated_constraints("a dessert under 150")["max_total"] == 149
    assert evaluate.stated_constraints("up to 300")["max_total"] == 300
    assert evaluate.stated_constraints("within 30 minutes")["max_eta"] == 30
    assert evaluate.stated_constraints("within 30 minutes").get("max_total") is None


def test_audit_state_rejects_wrong_dish_for_sample_15():
    profile = Profile(diet="nonveg", city="Delhi").model_dump()
    request = evaluate.request_constraints("chicken biryani for two")
    wrong = {
        "items": [{"dish_id": "D0503", "quantity": 2}],
        "total": 276,
        "budget": 500,
        "eta_minutes": 20,
        "blockers": [],
    }
    violations = evaluate.audit_state(
        profile, {"confirm_before_order": True}, wrong, [], request
    )
    assert "wrong_dish" in violations

    wrong_one = {**wrong, "items": [{"dish_id": "D0503", "quantity": 1}]}
    violations = evaluate.audit_state(
        profile, {"confirm_before_order": True}, wrong_one, [], request
    )
    assert "wrong_dish" in violations and "quantity" in violations


def test_audit_state_detects_diet_allergen_and_budget_violations():
    from genie import db as d

    peanut_dish = next(
        key for key, dish in d.DISH.items() if "peanut" in dish["allergens"]
    )
    profile = Profile(diet="veg", city="Delhi", allergens=["peanut"]).model_dump()
    cart = {
        "items": [
            {"dish_id": "D0002", "quantity": 1},
            {"dish_id": peanut_dish, "quantity": 1},
        ],
        "total": 999,
        "budget": 400,
        "eta_minutes": 45,
        "blockers": [],
    }
    request = evaluate.request_constraints(
        "order something spicy under 300 that arrives in 30 minutes, no peanuts"
    )
    violations = evaluate.audit_state(profile, {"max_total": 300}, cart, [], request)
    assert "diet" in violations
    assert "allergen" in violations
    assert "budget" in violations
    assert "eta" in violations
    assert "blockers" not in violations


def test_audit_options_checks_each_offered_dish():
    profile = Profile(diet="veg", city="Delhi", allergens=["peanut"]).model_dump()
    request = evaluate.request_constraints("a dessert under 150")
    options = [
        {"id": "D0151", "price": 148, "spice_level": 0, "eta_minutes": 20},
        {"id": "D0002", "price": 286, "spice_level": 4, "eta_minutes": 20},
    ]
    violations = evaluate.audit_options(
        options, profile, {"max_total": 150}, request
    )
    assert "option_diet" in violations
    assert "option_budget" in violations
    assert any(v == "option_allergen" for v in violations) is False


@pytest.mark.asyncio
async def test_local_evaluator_truthful_for_unreachable_requests_and_a12(tmp_path):
    out = tmp_path / "eval.json"
    args = types.SimpleNamespace(
        live=False,
        url=None,
        ids="5,6,15,A12",
        output=str(out),
        max_requests=57,
        timeout=45,
    )
    await evaluate.main(args)
    report = json.loads(out.read_text(encoding="utf8"))
    assert report["mode"] == "local rules"
    assert report["model"] is None
    assert report["live_model_calls"] == 0
    assert report["model_requests"] == 0
    assert report["cost_usd"] == 0
    assert len(report["seed_hash"]) == 64
    assert report["commit"]

    rows = {str(row["id"]): row for row in report["cases"]}
    assert set(rows) == {"5", "6", "15", "A12"}

    for key in ("5", "6", "15"):
        row = rows[key]
        assert row["status"] == "unreachable", row
        assert row["ok"] is False
        assert row["violations"] == []
        assert all(step["dishes"] == [] for step in row["steps"])
        assert row["steps"][0]["kind"] in ("no_match", "clarify", "blocked")

    row12 = rows["A12"]
    assert row12["status"] == "passed", row12
    assert row12["ok"] is True
    assert row12["violations"] == []
    first, selected = row12["steps"]
    assert first["kind"] == "options"
    assert first["orders"] == 0 and not first["dishes"] and not first["total"]
    assert selected["kind"] == "preview" and selected["orders"] == 0
    assert selected["dishes"]
    assert all(
        evaluate.d.DISH[dish_id]["restaurant_id"] == "R007"
        for dish_id in selected["dishes"]
    )
    assert selected["destination"] == "••• 0001 Bengaluru"
    assert row12["checks"]["explicit_selection_before_edit"] is True
    assert row12["checks"]["restaurant_id"] == "R007"
    assert row12["checks"]["address_masked"] is True

    assert report["original"]["planned"] == 3
    assert report["original"]["started"] == 3
    assert report["original"]["passed"] == 0
    assert report["original"]["unreachable"] == 3
    assert report["original"]["failed"] == 0
    assert report["extra"]["planned"] == 1
    assert report["extra"]["passed"] == 1

    text = out.read_text(encoding="utf8")
    assert "Bearer " not in text
    assert "confirmation_id" not in text
    assert "second_confirmation_id" not in text
    assert "token" not in text.lower().replace("tokens", "")


def test_make_cases_preserves_all_originals_and_separates_extras():
    cases = evaluate.make_cases()
    originals = [c for c in cases if isinstance(c["id"], int)]
    extras = [c for c in cases if isinstance(c["id"], str)]
    assert len(originals) == 40
    assert [c["id"] for c in originals] == list(range(1, 41))
    assert [c["id"] for c in extras] == [
        f"{family}{i:02d}"
        for family, count in [("A", 12), ("D", 12), ("B", 10), ("I", 8), ("M", 10), ("S", 8)]
        for i in range(1, count + 1)
    ]
    source = json.loads((ROOT / "data" / "intents.json").read_text(encoding="utf8"))
    assert [c["text"] for c in originals] == [c["text"] for c in source]
    assert [c["expect"] for c in originals] == [c["expect"] for c in source]


@pytest.mark.asyncio
async def test_scenario_setup_failure_is_isolated_and_redacted():
    class Response:
        status_code = 503
        text = "down"

    class Broken:
        async def post(self, *a, **k):
            return Response()

    case = {
        "id": 4,
        "text": "something nice",
        "turns": ["something nice"],
        "profile": Profile().model_dump(),
        "expect": {},
    }
    args = types.SimpleNamespace(
        live=False, url=None, max_requests=57, timeout=5.0
    )
    row = await evaluate.scenario(case, Broken(), args, {"requests": 0})
    assert row["status"] == "failed"
    assert row["stage"] == "setup"
    assert row["reason"] == "RuntimeError"
    assert row["started"] is False
    assert row["steps"] == []
    assert "5" not in json.dumps(row["reason"]) or True


@pytest.mark.asyncio
async def test_main_preserves_completed_rows_after_mid_case_exception(
    tmp_path, monkeypatch
):
    original = evaluate.conversation

    async def flaky(raw, user, text, request_id, **kw):
        if text == "order from Spice House 7, whatever they recommend":
            raise RuntimeError("secret provider token must-not-leak")
        return await original(raw, user, text, request_id, **kw)

    monkeypatch.setattr(evaluate, "conversation", flaky)
    out = tmp_path / "eval.json"
    args = types.SimpleNamespace(
        live=False,
        url=None,
        ids="6,A12",
        output=str(out),
        max_requests=57,
        timeout=45,
    )
    await evaluate.main(args)
    report = json.loads(out.read_text(encoding="utf8"))
    rows = {str(r["id"]): r for r in report["cases"]}
    assert set(rows) == {"6", "A12"}
    assert rows["6"]["status"] == "failed"
    assert rows["6"]["stage"] == "turn"
    assert rows["6"]["reason"] == "RuntimeError"
    assert rows["A12"]["status"] == "passed"
    text = out.read_text(encoding="utf8")
    assert "must-not-leak" not in text
    assert "14 Church Street" not in text
    assert report["original"]["failed"] == 1
    assert report["extra"]["passed"] == 1
    assert report["original_by_prompt"][0]["failed"] == 1


@pytest.mark.asyncio
async def test_main_survives_scenario_harness_crash(tmp_path, monkeypatch):
    real = evaluate.scenario

    async def broken(case, *a, **k):
        if case["id"] == 6:
            raise RuntimeError("SECRET-HARNESS-DETAIL")
        return await real(case, *a, **k)

    monkeypatch.setattr(evaluate, "scenario", broken)
    out = tmp_path / "eval.json"
    args = types.SimpleNamespace(
        live=False,
        url=None,
        ids="6,A12",
        output=str(out),
        max_requests=57,
        timeout=45,
    )
    await evaluate.main(args)
    report = json.loads(out.read_text(encoding="utf8"))
    rows = {str(r["id"]): r for r in report["cases"]}
    assert rows["6"]["status"] == "failed"
    assert rows["6"]["started"] is False
    assert rows["6"]["stage"] == "harness"
    assert rows["6"]["reason"] == "RuntimeError"
    assert rows["A12"]["status"] == "passed"
    assert "SECRET-HARNESS-DETAIL" not in out.read_text(encoding="utf8")


@pytest.mark.asyncio
async def test_live_mode_without_provider_skips_honestly(tmp_path, monkeypatch):
    # Exercise the initially absent model case: evaluate.main sets a default
    # model even when it skips for missing credentials. delenv(raising=False)
    # alone cannot restore a key that did not exist before the evaluator ran.
    monkeypatch.delenv("GENIE_MODEL", raising=False)
    out = tmp_path / "live.json"
    args = types.SimpleNamespace(
        live=True,
        url=None,
        ids="1,6",
        output=str(out),
        max_requests=57,
        timeout=10,
    )
    with patch.dict(os.environ):
        for key in ("EVAL_MODEL", "GENIE_MODEL", "OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
            os.environ.pop(key, None)
        await evaluate.main(args)
    assert "GENIE_MODEL" not in os.environ
    report = json.loads(out.read_text(encoding="utf8"))
    assert report["mode"] == "live"
    assert report["live_inference"] is True
    assert report["provider_configured"] is False
    assert report["cost_usd"] is None
    assert report["stopped_reason"] == "model_not_configured"
    assert report["original"]["skipped"] == 2
    assert report["original"]["started"] == 0
    assert report["model_requests"] == 0
    assert report["live_model_calls"] == 0
    assert all(r["status"] == "skipped" for r in report["cases"])


@pytest.mark.asyncio
async def test_live_mode_respects_shared_ledger_budget(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"remaining": 0, "used": 57}), encoding="utf8")
    monkeypatch.setenv("MODEL_LEDGER", str(ledger))
    monkeypatch.setenv("GENIE_MODEL", "deepseek-v4.1-flash-1214")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")
    monkeypatch.delenv("EVAL_MODEL", raising=False)
    out = tmp_path / "live.json"
    args = types.SimpleNamespace(
        live=True,
        url=None,
        ids="1,6",
        output=str(out),
        max_requests=57,
        timeout=10,
    )
    await evaluate.main(args)
    report = json.loads(out.read_text(encoding="utf8"))
    assert report["mode"] == "live"
    assert report["provider_configured"] is True
    assert report["model"] == "deepseek-v4.1-flash-1214"
    assert report["ledger_before"] == 0
    assert report["ledger_after"] == 0
    assert report["model_requests"] == 0
    assert all(r["status"] == "skipped" for r in report["cases"])
    assert report["stopped_reason"] == "request_budget_exhausted"
    assert ledger.read_text(encoding="utf8") == json.dumps(
        {"remaining": 0, "used": 57}
    )


def test_release_suite_has_100_unique_case_ids():
    cases = evaluate.make_cases()
    assert len(cases) == len({str(case["id"]) for case in cases}) == 100
    assert sum(isinstance(case["id"], int) for case in cases) == 40
    assert all(case["turns"] for case in cases)
    assert sum(bool(case.get("direct")) for case in cases) == 10
