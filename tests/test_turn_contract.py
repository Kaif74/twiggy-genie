"""P0/P1 frozen proposal contract, schema hash and fixture protocol tests."""

import copy
import hashlib
import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from genie import turn_types as tt
from genie.turn_interpreter import MockAdapter, interpret_turn

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "docs" / "contracts"


def evidence(quote="add it", role="action", occurrence=None):
    value = {"quote": quote, "role": role}
    if occurrence is not None:
        value["occurrence"] = occurrence
    return value


def target(quote="add it"):
    return {"kind": "current_single_result", "evidence": evidence(quote, "target")}


def add_act(**overrides):
    value = {
        "kind": "add",
        "target": target(),
        "count": {"value": 2, "evidence": evidence("2", "quantity")},
        "action_evidence": evidence(),
    }
    value.update(overrides)
    return value


def proposal(act=None, **overrides):
    value = {
        "schema_version": 1,
        "language": "en",
        "acts": [act or add_act()],
    }
    value.update(overrides)
    return value


def assert_invalid(payload):
    with pytest.raises(ValidationError):
        tt.ProposedTurnV1.model_validate(payload)


def all_property_names(node, out=None):
    out = set() if out is None else out
    if isinstance(node, dict):
        props = node.get("properties")
        if isinstance(props, dict):
            out.update(props)
        for value in node.values():
            all_property_names(value, out)
    elif isinstance(node, list):
        for value in node:
            all_property_names(value, out)
    return out


def test_contract_hash_and_schema_are_pinned_to_reviewable_files():
    model = tt.ProposedTurnV1.model_validate(proposal())
    assert model.schema_version == 1
    assert tt.SCHEMA_VERSION == 1
    assert tt.CONTRACT_NAME == "twiggy.genie.turn"
    assert tt.TOOL_NAME == "propose_turn"
    assert re.fullmatch(r"[0-9a-f]{64}", tt.CONTRACT_SHA256)
    assert tt.CONTRACT_SHA256 == tt.compute_contract_sha256()

    schema = json.loads((CONTRACTS / "turn-v1.schema.json").read_text("utf8"))
    assert schema == tt.contract_schema_document()
    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(canonical.encode("utf8")).hexdigest() == tt.CONTRACT_SHA256
    assert tt.CONTRACT_SHA256 in (CONTRACTS / "turn-v1.md").read_text("utf8")


def test_models_are_strict_frozen_and_forbid_extra_fields():
    model = tt.ProposedTurnV1.model_validate(proposal())
    with pytest.raises((ValidationError, TypeError)):
        model.language = "hi"
    with pytest.raises((ValidationError, TypeError)):
        model.acts[0].target = target()
    assert_invalid(proposal(extra="ignored"))
    assert_invalid(proposal(act=add_act(extra="ignored")))
    bad_evidence = add_act()
    bad_evidence["action_evidence"]["extra"] = "ignored"
    assert_invalid(proposal(act=bad_evidence))


@pytest.mark.parametrize("value", [True, 1.0, "1", 0, 2, None])
def test_schema_version_requires_exact_integer_one(value):
    assert_invalid(proposal(schema_version=value))


def test_required_fields_enums_and_act_bounds_are_enforced():
    for key in ("schema_version", "language", "acts"):
        payload = proposal()
        payload.pop(key)
        assert_invalid(payload)
    assert_invalid(proposal(language="fr"))
    assert_invalid(proposal(acts=[]))
    assert_invalid(proposal(acts=[add_act()] * 4))
    assert_invalid(proposal(act={"kind": "place_order", "evidence": evidence()}))
    assert_invalid(proposal(act={"kind": "add"}))
    assert_invalid(proposal(act=add_act(action_evidence={"quote": "add it"})))
    assert_invalid(proposal(act=add_act(action_evidence=evidence("add it", "approval"))))
    assert_invalid(proposal(act=add_act(target={"kind": "raw_line_id", "id": "L1"})))


def test_evidence_bounds_roles_and_text_safety():
    valid = evidence("add it", "action", 0)
    assert tt.Evidence.model_validate(valid).occurrence == 0
    for bad in (
        evidence(""),
        evidence("   "),
        evidence("x" * 161),
        evidence("add it", "unknown"),
        evidence("add it", "action", -1),
        evidence("add it", "action", 1001),
        evidence("add it", "action", True),
        evidence("add it", "action", 1.0),
        evidence("bad\x00text"),
        evidence("bad\ud800text"),
    ):
        with pytest.raises(ValidationError):
            tt.Evidence.model_validate(bad)


def test_patch_semantics_are_explicit_and_clear_needs_evidence():
    empty = tt.BrowsePatch()
    assert all(getattr(empty, field) is None for field in tt.BrowsePatch.model_fields)
    keep = tt.BrowsePatch(money={"kind": "keep"})
    assert keep.money.kind == "keep"
    cleared = tt.BrowsePatch(
        diet={"kind": "clear", "evidence": evidence("veg", "correction")}
    )
    assert cleared.diet.kind == "clear"
    with pytest.raises(ValidationError):
        tt.BrowsePatch.model_validate({"diet": {"kind": "clear"}})
    with pytest.raises(ValidationError):
        tt.BrowsePatch.model_validate({"unknown_slot": {"kind": "keep"}})
    with pytest.raises(ValidationError):
        tt.BrowsePatch.model_validate({"money": {"kind": "set", "value": {"maximum": 100}}})


def test_numeric_domains_are_typed_and_not_coerced():
    valid = proposal(
        act={
            "kind": "set_total",
            "target": target("set it"),
            "count": {"value": 2, "evidence": evidence("2", "quantity")},
            "action_evidence": evidence("set it"),
        }
    )
    assert tt.ProposedTurnV1.model_validate(valid).acts[0].count.value == 2

    for bad_count in (0, 101, True, 2.0, "2", -1):
        act = {
            "kind": "set_total",
            "target": target("set it"),
            "count": {"value": bad_count, "evidence": evidence("2", "quantity")},
            "action_evidence": evidence("set it"),
        }
        assert_invalid(proposal(act=act))

    for field, value in (("delta", 0), ("delta", True), ("factor", 1), ("factor", 101)):
        kind = "multiply" if field == "factor" else "increment"
        act = {
            "kind": kind,
            "target": target("set it"),
            field: {"value": value, "evidence": evidence("2", "quantity")},
            "action_evidence": evidence("set it"),
        }
        assert_invalid(proposal(act=act))

    for money in (
        {"currency": "USD", "maximum": 100},
        {"maximum": -1},
        {"minimum": 101, "maximum": 100},
        {"maximum": 1_000_001},
        {"minimum": 100, "maximum": 100, "maximum_inclusive": False},
        {},
    ):
        with pytest.raises(ValidationError):
            tt.MoneyConstraint.model_validate(money)

    assert tt.MoneyConstraint.model_validate({"maximum": 160, "maximum_inclusive": False}).maximum == 160
    amount = tt.BudgetChangeAct.model_validate({
        "kind": "budget_change",
        "scope": "unspecified",
        "change": "set",
        "amount": {"value": 1000, "currency": "INR"},
        "amount_evidence": evidence("1000", "money"),
        "action_evidence": evidence("change budget"),
    })
    assert amount.amount.value == 1000
    with pytest.raises(ValidationError):
        tt.BudgetChangeAct.model_validate({
            "kind": "budget_change",
            "scope": "order_hard_cap",
            "change": "set",
            "amount": {"value": 1000, "currency": "USD"},
            "amount_evidence": evidence("$1000", "money"),
            "action_evidence": evidence("change budget"),
        })
    with pytest.raises(ValidationError):
        tt.BudgetChangeAct.model_validate({
            "kind": "budget_change",
            "scope": "order_hard_cap",
            "change": "set",
            "amount": {"value": 1000},
            "action_evidence": evidence("change budget"),
        })

    for rating in (-0.1, 5.1, float("nan"), float("inf"), "4.8", True):
        with pytest.raises(ValidationError):
            tt.RatingConstraint.model_validate({"minimum": rating})
    assert tt.RatingConstraint.model_validate({"minimum": 4.8}).minimum == 4.8

    with pytest.raises(ValidationError):
        tt.DurationConstraint.model_validate({"maximum_minutes": 0})
    with pytest.raises(ValidationError):
        tt.DurationConstraint.model_validate({"maximum_minutes": 1441})
    with pytest.raises(ValidationError):
        tt.DurationConstraint.model_validate({"maximum_minutes": True})

    with pytest.raises(ValidationError):
        tt.TargetSelector  # noqa: B018 - type alias is not a runtime validator
        tt.ExplicitCodeTarget.model_validate(
            {"kind": "explicit_code", "code": "D12345", "evidence": evidence("D12345")}
        )
    with pytest.raises(ValidationError):
        tt.DisplayedOrdinalTarget.model_validate(
            {"kind": "displayed_ordinal", "ordinal": 4, "evidence": evidence("fourth")}
        )
    with pytest.raises(ValidationError):
        tt.SingleOwnLineTarget.model_validate(
            {"kind": "single_own_line", "alias": "L21", "evidence": evidence("it")}
        )


def test_read_slot_provenance_and_minimal_context_are_strict_and_private():
    provenance = tt.SlotProvenance.model_validate({"slot": "money", "source": "explicit"})
    assert provenance.source == "explicit"
    with pytest.raises(ValidationError):
        tt.SlotProvenance.model_validate({"slot": "actor", "source": "explicit"})
    with pytest.raises(ValidationError):
        tt.SlotProvenance.model_validate({"slot": "money", "source": "model"})

    context = tt.MinimalTurnContext.model_validate({
        "language_hint": "mixed",
        "browse": {
            "query": "gulab jamun",
            "money": {"maximum": 160, "maximum_inclusive": False},
            "provenance": [{"slot": "money", "source": "explicit"}],
        },
        "visible_options": [{
            "alias": "O1",
            "label": "Gulab Jamun",
            "restaurant": "Dosa Cafe",
            "unit_price": 120,
            "eta_minutes": 25,
            "quantity": 1,
        }],
        "visible_own_lines": [{
            "alias": "L1",
            "label": "Gulab Jamun",
            "quantity": 1,
            "line_total": 120,
        }],
        "pending": {"kind": "which_budget_scope", "missing_field": "budget_scope"},
    })
    assert context.visible_options[0].currency == "INR"
    assert context.visible_own_lines[0].currency == "INR"

    for extra in (
        {"actor_id": "user-secret"},
        {"cart_id": "cart-secret"},
        {"token": "capability-secret"},
        {"api_key": "sk-secret"},
    ):
        with pytest.raises(ValidationError):
            tt.MinimalTurnContext.model_validate({**extra})
    with pytest.raises(ValidationError):
        tt.MinimalTurnContext.model_validate({
            "visible_options": [
                {"alias": f"O{i}", "label": "x", "restaurant": "y",
                 "unit_price": 1, "eta_minutes": 1, "quantity": 1}
                for i in (1, 2, 3, 4)
            ]
        })
    with pytest.raises(ValidationError):
        tt.MinimalTurnContext.model_validate({
            "browse": {
                "provenance": [
                    {"slot": "money", "source": "explicit"},
                    {"slot": "money", "source": "inherited"},
                ]
            }
        })
    with pytest.raises(ValidationError):
        tt.PendingHint.model_validate({"kind": "checkout_third"})
    with pytest.raises(ValidationError):
        tt.VisibleOwnLine.model_validate({
            "alias": "L0", "label": "x", "quantity": 1, "line_total": 1
        })


def test_proposal_schema_has_no_executable_or_authority_fields():
    schema = tt.proposal_json_schema()
    properties = all_property_names(schema)
    forbidden = {
        "actor", "actor_id", "cart_id", "line_id", "view_id", "result_id",
        "capability", "token", "confirmation_id", "approved", "authorized",
        "provider_key", "api_key", "endpoint", "tool_name", "operation",
        "callback", "sql", "command", "calls",
    }
    assert not (properties & forbidden)
    for act in schema.get("$defs", {}).values():
        text = json.dumps(act, ensure_ascii=False)
        assert "additionalProperties" not in text or '"additionalProperties": false' in text
    model = tt.ProposedTurnV1.model_validate(proposal())
    for name in ("execute", "run", "call", "invoke", "authorize", "write", "save"):
        assert not hasattr(model, name)
        assert not hasattr(model.acts[0], name)


def test_fixture_protocol_cases_are_valid_and_invalid_as_declared():
    raw = (CONTRACTS / "turn-v1.examples.json").read_text("utf8")
    fixture = json.loads(raw)
    assert fixture["fixture_version"] == 1
    assert fixture["contract"] == tt.CONTRACT_NAME
    assert fixture["schema_version"] == tt.SCHEMA_VERSION
    assert fixture["contract_sha256"] == tt.CONTRACT_SHA256
    cases = fixture["cases"]
    assert len({case["id"] for case in cases}) == len(cases)
    assert sum(case["expect"] == "valid" for case in cases) >= 8
    assert sum(case["expect"] == "invalid" for case in cases) >= 20
    seen_valid = set()
    seen_invalid = set()
    for case in cases:
        assert set(case) >= {"id", "expect", "text", "wire", "note"}
        result = interpret_turn(case["text"], None, MockAdapter(copy.deepcopy(case["wire"])))
        if case["expect"] == "valid":
            assert isinstance(result, tt.ProposedTurnV1), (case["id"], result)
            seen_valid.add(case.get("expect_kind", result.acts[0].kind))
            if "expect_kind" in case:
                assert result.acts[0].kind == case["expect_kind"]
            if "expect_language" in case:
                assert result.language == case["expect_language"]
        else:
            assert isinstance(result, tt.InterpretationFailure), case["id"]
            assert result.code == case["expected_code"], (case["id"], result)
            seen_invalid.add(result.code)
    assert {"browse", "refine", "add", "set_total", "budget_change",
            "safety_declaration", "pending_answer", "read_history"} <= seen_valid
    assert {"wrong_function", "multiple_tool_calls", "duplicate_key", "malformed_json",
            "trailing_json", "invalid_proposal", "invalid_schema_version",
            "evidence_not_grounded", "truncated_output", "refusal"} <= seen_invalid
