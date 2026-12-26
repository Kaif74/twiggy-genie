"""Adversarial P0/P1 contract-boundary regressions from independent review."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import jsonschema
import pytest
from pydantic import ValidationError

from genie import turn_types as tt
from genie.turn_interpreter import (
    MockAdapter,
    decode_proposal_json,
    decode_wire_output,
    interpret_turn,
    make_failure,
    verify_turn_evidence,
)

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "docs" / "contracts"


def evidence(quote="add it", role="action", **extra):
    return {"quote": quote, "role": role, **extra}


def valid_arguments(quote="hello", role="action"):
    return {
        "schema_version": 1,
        "language": "en",
        "acts": [{"kind": "greeting", "evidence": evidence(quote, role)}],
    }


def wire(arguments=None, *, name=tt.TOOL_NAME, finish="tool_calls", **message_extra):
    if arguments is None:
        arguments = json.dumps(valid_arguments(), ensure_ascii=False)
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "call_fixture_1",
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }],
        **message_extra,
    }
    return {
        "id": "chatcmpl-fixture",
        "model": "fixture",
        "choices": [{"index": 0, "finish_reason": finish, "message": message}],
    }


def proposal(act=None, **overrides):
    value = {
        "schema_version": 1,
        "language": "en",
        "acts": [act or {"kind": "greeting", "evidence": evidence()}],
    }
    value.update(overrides)
    return value


def add_act(*, target_role="target", quantity_role="quantity", action_role="action"):
    return {
        "kind": "add",
        "target": {
            "kind": "current_single_result",
            "evidence": evidence("add it", target_role),
        },
        "count": {"value": 2, "evidence": evidence("2", quantity_role)},
        "action_evidence": evidence("add it", action_role),
    }


def refine_act(slot, value, evidence_role, quote="refine"):
    return {
        "kind": "refine",
        "patches": {
            slot: {
                "kind": "set",
                "value": value,
                "evidence": evidence(quote, evidence_role),
            }
        },
        "evidence": evidence(quote, "action"),
    }


def fixture():
    return json.loads((CONTRACTS / "turn-v1.examples.json").read_text("utf8"))


def fixture_case(case_id):
    return next(case for case in fixture()["cases"] if case["id"] == case_id)


def fixture_arguments(case_id):
    case = fixture_case(case_id)
    return json.loads(
        case["wire"]["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    )


def nested(depth):
    node = {}
    for _ in range(depth):
        node = {"nested": node}
    return node


def test_huge_integer_is_typed_failure_in_proposal_json_and_wire_envelopes():
    huge = "9" * 5000
    prop = (
        '{"schema_version":1,"language":"en","acts":[{"kind":"greeting",'
        '"evidence":{"quote":"hi","role":"action"},"value":' + huge + "}]}"
    )
    assert len(prop) < 8192
    result = decode_proposal_json(prop)
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "number_too_large"
    assert "9999" not in result.message

    dict_result = decode_proposal_json(
        proposal({"kind": "greeting", "evidence": evidence(), "value": 10**5000})
    )
    assert isinstance(dict_result, tt.InterpretationFailure)
    assert dict_result.code == "number_too_large"

    raw_envelope = (
        '{"id":"x","model":"fixture","choices":[{"index":'
        + huge
        + ',"message":{"role":"assistant","content":null}}]}'
    )
    wire_result = decode_wire_output(raw_envelope)
    assert isinstance(wire_result, tt.InterpretationFailure)
    assert wire_result.code == "number_too_large"

    args_with_huge = (
        '{"schema_version":1,"language":"en","acts":[{"kind":"greeting",'
        '"evidence":{"quote":"hi","role":"action"},"value":' + huge + "}]}"
    )
    args_result = decode_wire_output(wire(args_with_huge))
    assert isinstance(args_result, tt.InterpretationFailure)
    assert args_result.code == "number_too_large"

    dict_args = valid_arguments()
    dict_args["value"] = 10**5000
    dict_args_result = decode_wire_output(wire(dict_args))
    assert isinstance(dict_args_result, tt.InterpretationFailure)
    assert dict_args_result.code == "number_too_large"


def test_preparsed_dict_inputs_enforce_size_depth_finite_json_shape_and_cycles():
    oversized_envelope = wire("x" * 20_000)
    result = decode_wire_output(oversized_envelope)
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "oversized_output"

    oversized_args = valid_arguments()
    oversized_args["padding"] = "x" * 9_000
    result = decode_proposal_json(oversized_args)
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "oversized_output"
    result = decode_wire_output(wire(oversized_args))
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "oversized_output"

    deep_envelope = wire()
    deep_envelope["extra"] = nested(20)
    result = decode_wire_output(deep_envelope)
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "nesting_too_deep"
    deep_args = valid_arguments()
    deep_args["padding"] = nested(20)
    result = decode_proposal_json(deep_args)
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "nesting_too_deep"

    nan_envelope = wire()
    nan_envelope["extra"] = float("nan")
    result = decode_wire_output(nan_envelope)
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "non_finite_number"
    nan_args = valid_arguments()
    nan_args["value"] = float("inf")
    result = decode_proposal_json(nan_args)
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "non_finite_number"

    cycle_envelope = wire()
    cycle_envelope["extra"] = cycle_envelope
    result = decode_wire_output(cycle_envelope)
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "invalid_response"
    cycle_args = valid_arguments()
    cycle_args["self"] = cycle_args
    result = decode_proposal_json(cycle_args)
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "invalid_proposal"
    result = decode_wire_output(wire(cycle_args))
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "invalid_response"

    bad_shape_envelope = wire()
    bad_shape_envelope["extra"] = {1, 2}
    result = decode_wire_output(bad_shape_envelope)
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "invalid_response"
    bad_shape_args = valid_arguments()
    bad_shape_args["value"] = (1, 2)
    result = decode_proposal_json(bad_shape_args)
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "invalid_proposal"
    nonstring_key_envelope = wire()
    nonstring_key_envelope[10] = "x"
    result = decode_wire_output(nonstring_key_envelope)
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "invalid_response"
    nonstring_key_args = valid_arguments()
    nonstring_key_args[10] = "x"
    result = decode_proposal_json(nonstring_key_args)
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "invalid_proposal"


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (lambda w: w["choices"][0]["message"].update(role="user"), "invalid_response"),
        (lambda w: w["choices"][0]["message"].pop("role"), "invalid_response"),
        (lambda w: w["choices"][0].update(finish_reason="stop"), "invalid_response"),
        (lambda w: w["choices"][0].update(finish_reason=None), "invalid_response"),
        (lambda w: w["choices"][0].pop("finish_reason"), "invalid_response"),
        (lambda w: w["choices"][0]["message"].update(content=[]), "invalid_response"),
        (lambda w: w["choices"][0]["message"].update(content=["text"]), "invalid_response"),
        (lambda w: w["choices"][0]["message"].update(content=True), "invalid_response"),
        (lambda w: w["choices"][0]["message"].update(content=False), "invalid_response"),
        (lambda w: w["choices"][0]["message"].update(content=0), "invalid_response"),
        (lambda w: w["choices"][0]["message"].update(content="plain answer"), "no_tool_call"),
        (lambda w: w["choices"][0]["message"].update(refusal=True), "refusal"),
        (lambda w: w["choices"][0]["message"].update(tool_calls={"bad": True}), "invalid_response"),
        (lambda w: w["choices"][0]["message"]["tool_calls"][0].pop("function"), "invalid_response"),
        (lambda w: w["choices"][0]["message"]["tool_calls"][0].update(function="not-a-dict"), "invalid_response"),
        (lambda w: w["choices"][0].update(index=1), "invalid_response"),
    ],
)
def test_invalid_mixed_or_nonassistant_envelopes_are_typed_failures(mutate, expected):
    value = wire()
    mutate(value)
    result = decode_wire_output(value)
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == expected


def test_assistant_tool_call_with_empty_string_content_remains_accepted():
    value = wire()
    value["choices"][0]["message"]["content"] = ""
    result = decode_wire_output(value)
    assert isinstance(result, tt.ProposedTurnV1)


def test_malformed_typed_failure_objects_fail_safely_without_raw_leak():
    bad = tt.InterpretationFailure.model_construct(
        code="unknown_code",
        stage="decode",
        http_status=None,
        message="raw secret provider body",
    )
    result = interpret_turn("hello", None, MockAdapter(bad))
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "invalid_response"
    assert "secret" not in result.message
    assert "unknown_code" not in result.message

    valid_failure = tt.InterpretationFailure(
        code="timeout", stage="transport", http_status=None, message="safe"
    )
    for update in (
        {"code": "unknown_code"},
        {"stage": "unknown"},
        {"http_status": 999},
        {"message": ""},
    ):
        corrupted = valid_failure.model_copy(update=update)
        result = interpret_turn("hello", None, MockAdapter(corrupted))
        assert isinstance(result, tt.InterpretationFailure)
        assert result.code == "invalid_response"
        assert "safe" not in result.message or result.message != "safe"

    direct = make_failure("unknown_code")
    assert isinstance(direct, tt.InterpretationFailure)
    assert direct.code == "invalid_response"
    assert "unknown_code" not in direct.message


def test_corrupted_typed_proposals_are_revalidated_not_trusted():
    valid = tt.ProposedTurnV1.model_validate(valid_arguments("hello"))
    for corrupted in (
        valid.model_copy(update={"schema_version": 2}),
        valid.model_copy(update={"acts": ()}),
        valid.model_copy(update={"license": "trusted"}),
        tt.ProposedTurnV1.model_construct(schema_version=1, language="en", acts=[{"kind": "garbage"}]),
        tt.ProposedTurnV1.model_construct(schema_version=2, language="en", acts=[]),
    ):
        result = interpret_turn("hello", None, MockAdapter(corrupted))
        assert isinstance(result, tt.InterpretationFailure)
        assert result.code in {"invalid_proposal", "invalid_schema_version"}
        failure = verify_turn_evidence(corrupted, "hello")
        assert isinstance(failure, tt.InterpretationFailure)
        assert failure.code in {"invalid_proposal", "invalid_schema_version"}


def test_deep_immutability_and_revalidation_prevent_list_and_copy_bypasses():
    model = tt.ProposedTurnV1.model_validate(valid_arguments("hello"))
    assert isinstance(model.acts, tuple)
    with pytest.raises((AttributeError, TypeError)):
        model.acts.append(valid_arguments()["acts"][0])
    with pytest.raises((AttributeError, TypeError, ValidationError)):
        model.acts = ()

    option = {
        "alias": "O1",
        "label": "Vada Pav",
        "restaurant": "Dosa Cafe",
        "unit_price": 92,
        "eta_minutes": 20,
        "quantity": 1,
    }
    line = {
        "alias": "L1",
        "label": "Vada Pav",
        "quantity": 1,
        "line_total": 92,
    }
    context = tt.MinimalTurnContext.model_validate({
        "language_hint": "en",
        "visible_options": [option],
        "visible_own_lines": [line],
    })
    assert isinstance(context.visible_options, tuple)
    assert isinstance(context.visible_own_lines, tuple)
    with pytest.raises((AttributeError, TypeError)):
        context.visible_options.append(option)
    with pytest.raises((AttributeError, TypeError)):
        context.visible_own_lines.append(line)
    with pytest.raises((AttributeError, TypeError, ValidationError)):
        context.visible_options = ()
    browse_context = tt.BrowseContext.model_validate({
        "provenance": [{"slot": "money", "source": "explicit"}]
    })
    assert isinstance(browse_context.provenance, tuple)
    with pytest.raises((AttributeError, TypeError)):
        browse_context.provenance.append({"slot": "diet", "source": "explicit"})

    with pytest.raises(ValidationError):
        tt.ProposedTurnV1.model_validate(model.model_copy(update={"schema_version": 2}))
    with pytest.raises(ValidationError):
        tt.ProposedTurnV1.model_validate(model.model_copy(update={"acts": ()}))
    with pytest.raises(ValidationError):
        tt.ProposedTurnV1.model_validate(
            model.model_copy(update={"acts": ({"kind": "garbage"},)})
        )
    with pytest.raises(ValidationError):
        tt.ProposedTurnV1.model_validate(
            tt.ProposedTurnV1.model_construct(schema_version=2, language="en", acts=[])
        )
    with pytest.raises(ValidationError):
        tt.MinimalTurnContext.model_validate(
            context.model_copy(update={"visible_options": context.visible_options + ({"alias": "O1"},)})
        )
    with pytest.raises(ValidationError):
        tt.InterpretationFailure.model_validate(
            tt.InterpretationFailure.model_construct(
                code="bogus", stage="decode", http_status=None, message="x"
            )
        )


def test_adapter_receives_only_revalidated_defensive_context_and_never_bad_context():
    calls = []

    class CaptureAdapter:
        def propose(self, request):
            calls.append(request)
            try:
                request.minimal_context.visible_options.clear()
            except (AttributeError, TypeError, ValidationError):
                pass
            try:
                request.minimal_context.visible_options = ()
            except (AttributeError, TypeError, ValidationError):
                pass
            return wire(json.dumps(valid_arguments("hello")))

    original_options = [{
        "alias": "O1",
        "label": "Vada Pav",
        "restaurant": "Dosa Cafe",
        "unit_price": 92,
        "eta_minutes": 20,
        "quantity": 1,
    }]
    original_context = {"language_hint": "mixed", "visible_options": original_options}
    before = copy.deepcopy(original_context)
    result = interpret_turn("hello", original_context, CaptureAdapter())
    assert isinstance(result, tt.ProposedTurnV1)
    assert len(calls) == 1
    received = calls[0].minimal_context
    assert isinstance(received, tt.MinimalTurnContext)
    assert isinstance(received.visible_options, tuple)
    assert set(received.model_dump()) == set(tt.MinimalTurnContext.model_fields)
    assert original_context == before

    class MustNotRun:
        calls = 0

        def propose(self, request):
            self.calls += 1
            return wire(json.dumps(valid_arguments("hello")))

    bad_cases = [
        {"language_hint": "en", "visible_options": [{**original_options[0], "actor_id": "secret"}]},
        {"language_hint": "en", "visible_options": [original_options[0], original_options[0]]},
        {"language_hint": "en", "visible_options": [{"alias": "O1"}]},
        {"language_hint": "en", "actor_id": "secret"},
    ]
    valid_context = tt.MinimalTurnContext.model_validate({"language_hint": "en"})
    bad_cases.extend([
        valid_context.model_copy(update={
            "visible_options": ({"alias": "O1", "label": "x", "restaurant": "y",
                                 "unit_price": 1, "eta_minutes": 1, "quantity": 1},
                                {"alias": "O1", "label": "x", "restaurant": "y",
                                 "unit_price": 1, "eta_minutes": 1, "quantity": 1})
        }),
        valid_context.model_copy(update={"actor_id": "secret"}),
    ])
    for bad_context in bad_cases:
        adapter = MustNotRun()
        failure = interpret_turn("hello", bad_context, adapter)
        assert isinstance(failure, tt.InterpretationFailure)
        assert failure.code == "invalid_input"
        assert "secret" not in failure.message
        assert adapter.calls == 0


def test_schema_requires_all_discriminators_and_matches_decoder_fixtures():
    schema = json.loads((CONTRACTS / "turn-v1.schema.json").read_text("utf8"))
    assert schema == tt.contract_schema_document()
    for name, definition in schema.get("$defs", {}).items():
        if "kind" in definition.get("properties", {}):
            assert "kind" in definition.get("required", []), name
            assert "actor_id" not in definition.get("properties", {})
    assert "kind" in schema["$defs"]["AddAct"]["required"]
    validator = jsonschema.Draft202012Validator(schema)

    missing_kind = add_act()
    missing_kind.pop("kind")
    payload = proposal(missing_kind)
    assert not validator.is_valid(payload)
    with pytest.raises(ValidationError):
        tt.ProposedTurnV1.model_validate(payload)
    result = decode_proposal_json(json.dumps(payload))
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "invalid_proposal"

    missing_patch_kind = {
        "kind": "refine",
        "patches": {
            "diet": {
                "value": {"diet": "veg"},
                "evidence": evidence("veg", "subject"),
            }
        },
        "evidence": evidence("veg", "action"),
    }
    payload = proposal(missing_patch_kind)
    assert not validator.is_valid(payload)
    with pytest.raises(ValidationError):
        tt.ProposedTurnV1.model_validate(payload)
    result = decode_proposal_json(json.dumps(payload))
    assert isinstance(result, tt.InterpretationFailure)
    assert result.code == "invalid_proposal"

    fixture_data = fixture()
    for case in fixture_data["cases"]:
        if case["expect"] != "valid":
            continue
        args = json.loads(
            case["wire"]["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        )
        assert validator.is_valid(args), case["id"]
        decoded = decode_proposal_json(json.dumps(args))
        assert isinstance(decoded, tt.ProposedTurnV1), case["id"]


def test_field_specific_evidence_roles_are_enforced_in_models_decoder_and_schema():
    def reject(payload):
        with pytest.raises(ValidationError):
            tt.ProposedTurnV1.model_validate(payload)
        result = decode_proposal_json(json.dumps(payload))
        assert isinstance(result, tt.InterpretationFailure)
        assert result.code == "invalid_proposal"

    valid = proposal(add_act())
    assert isinstance(tt.ProposedTurnV1.model_validate(valid), tt.ProposedTurnV1)
    for act in (
        add_act(target_role="action"),
        add_act(quantity_role="money"),
        add_act(action_role="target"),
    ):
        reject(proposal(act))

    budget = {
        "kind": "budget_change",
        "scope": "unspecified",
        "change": "set",
        "amount": {"value": 1000, "currency": "INR"},
        "amount_evidence": evidence("1000", "money"),
        "action_evidence": evidence("change budget", "action"),
    }
    assert isinstance(tt.ProposedTurnV1.model_validate(proposal(budget)), tt.ProposedTurnV1)
    bad_budget_money = copy.deepcopy(budget)
    bad_budget_money["amount_evidence"]["role"] = "quantity"
    reject(proposal(bad_budget_money))
    bad_budget_action = copy.deepcopy(budget)
    bad_budget_action["action_evidence"]["role"] = "money"
    reject(proposal(bad_budget_action))

    valid_refines = [
        refine_act("money", {"maximum": 160, "maximum_inclusive": False}, "money", "under 160"),
        refine_act("rating", {"minimum": 4.5}, "rating", "4.5"),
        refine_act("dish_rating", {"minimum": 4.5}, "rating", "4.5"),
        refine_act("restaurant_rating", {"minimum": 4.2}, "rating", "4.2"),
        refine_act("duration", {"maximum_minutes": 30}, "time", "30 minutes"),
        refine_act("quantity", {"value": 2}, "quantity", "2"),
        refine_act("spice", {"level": "spicy", "minimum": 4}, "subject", "spicy"),
        refine_act("cuisine", {"cuisine": "Desserts"}, "subject", "desserts"),
        refine_act("diet", {"diet": "veg"}, "subject", "veg"),
    ]
    for act in valid_refines:
        assert isinstance(tt.ProposedTurnV1.model_validate(proposal(act)), tt.ProposedTurnV1)
    for slot, value, quote, wrong_role in (
        ("money", {"maximum": 160}, "under 160", "quantity"),
        ("rating", {"minimum": 4.5}, "4.5", "money"),
        ("dish_rating", {"minimum": 4.5}, "4.5", "money"),
        ("restaurant_rating", {"minimum": 4.2}, "4.2", "money"),
        ("duration", {"maximum_minutes": 30}, "30 minutes", "rating"),
        ("quantity", {"value": 2}, "2", "action"),
        ("spice", {"minimum": 4}, "spicy", "money"),
        ("cuisine", {"cuisine": "Desserts"}, "desserts", "rating"),
        ("diet", {"diet": "veg"}, "veg", "money"),
    ):
        reject(proposal(refine_act(slot, value, wrong_role, quote)))

    clear_money = {
        "kind": "refine",
        "patches": {
            "money": {
                "kind": "clear",
                "evidence": evidence("no price limit", "rating"),
            }
        },
        "evidence": evidence("no price limit", "correction"),
    }
    reject(proposal(clear_money))

    schema = tt.contract_schema_document()
    assert schema["$defs"]["MoneyEvidence"]["properties"]["role"]["const"] == "money"
    assert schema["$defs"]["TargetEvidence"]["properties"]["role"]["const"] == "target"
    assert schema["$defs"]["QuantityEvidence"]["properties"]["role"]["const"] == "quantity"
    assert schema["$defs"]["TimeEvidence"]["properties"]["role"]["const"] == "time"
    assert schema["$defs"]["RatingEvidence"]["properties"]["role"]["const"] == "rating"


def test_positive_fixtures_correct_misleading_semantics_and_target_evidence():
    browse = fixture_arguments("valid_browse_veg_max160")
    money = browse["acts"][0]["patches"]["money"]["value"]
    assert money["maximum"] == 160
    assert money["maximum_inclusive"] is False

    budget = fixture_arguments("valid_budget_change")
    assert budget["acts"][0]["scope"] == "unspecified"

    set_total = fixture_arguments("valid_set_total")
    target = set_total["acts"][0]["target"]
    assert target["kind"] in {"single_own_line", "named_own_line"}
    assert target["kind"] != "current_single_result"
    assert target["evidence"]["quote"].casefold() != "it"
    assert "make it 2" != fixture_case("valid_set_total")["text"].casefold()

    add = fixture_arguments("valid_add_two")
    add_target = add["acts"][0]["target"]
    assert add_target["evidence"]["quote"].casefold() == "it"
    assert add_target["evidence"]["quote"].casefold() != add["acts"][0]["action_evidence"]["quote"].casefold()

    for case in fixture()["cases"]:
        if case["expect"] != "valid":
            continue
        args = json.loads(
            case["wire"]["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        )
        for act in args["acts"]:
            target = act.get("target")
            if not isinstance(target, dict):
                continue
            quote = tt.Evidence.model_validate(target["evidence"]).quote.casefold()
            kind = target["kind"]
            if kind == "named_dish":
                refs = [target["name"], target.get("venue") or "", target.get("variant") or ""]
                assert any(quote in ref.casefold() for ref in refs), case["id"]
            elif kind == "named_own_line":
                refs = [target["name"], target.get("alias") or ""]
                assert any(quote in ref.casefold() for ref in refs), case["id"]
            elif kind == "explicit_code":
                assert quote == target["code"].casefold(), case["id"]
            elif kind == "single_own_line":
                assert quote == target["alias"].casefold(), case["id"]


def test_browse_contract_represents_legacy_filter_families_and_mapping_is_documented():
    context = tt.MinimalTurnContext.model_validate({
        "language_hint": "mixed",
        "browse": {
            "query": "dosa",
            "cuisine": "South Indian",
            "topic_status": "unavailable",
            "spice": {"level": "spicy", "minimum": 4, "maximum": 5},
            "dish_rating": {"minimum": 4.5},
            "restaurant_rating": {"minimum": 4.2},
            "ranking": {"mode": "default", "exclude_cheapest": True},
            "excluded_cheapest_price": 120,
            "legacy": {
                "spend": 200,
                "add_on": False,
                "lowest_total": 120,
                "minutes": 0,
                "rating_pending": "dish",
                "city": "Delhi",
                "excluded_dish": "biryani",
                "history_mode": "usual",
                "exclude_last": True,
                "venues": ["Dosa Cafe"],
                "language": "hi",
            },
            "provenance": [
                {"slot": "cuisine", "source": "explicit"},
                {"slot": "spice", "source": "explicit"},
                {"slot": "dish_rating", "source": "explicit"},
                {"slot": "restaurant_rating", "source": "explicit"},
                {"slot": "ranking", "source": "explicit"},
            ],
        },
    })
    browse = context.browse
    assert browse.cuisine == "South Indian"
    assert browse.topic_status == "unavailable"
    assert browse.spice.level == "spicy"
    assert (browse.spice.minimum, browse.spice.maximum) == (4, 5)
    assert browse.dish_rating.minimum == 4.5
    assert browse.restaurant_rating.minimum == 4.2
    assert browse.ranking.exclude_cheapest is True
    assert browse.excluded_cheapest_price == 120
    assert browse.legacy.history_mode == "usual"
    assert browse.legacy.exclude_last is True
    assert browse.legacy.minutes == 0
    assert browse.legacy.venues == ("Dosa Cafe",)
    assert len(browse.provenance) == 5

    patch = tt.BrowsePatch.model_validate({
        "cuisine": {
            "kind": "set",
            "value": {"cuisine": "Desserts"},
            "evidence": evidence("desserts", "subject"),
        },
        "spice": {
            "kind": "set",
            "value": {"level": "mild", "maximum": 2},
            "evidence": evidence("mild", "subject"),
        },
        "dish_rating": {
            "kind": "set",
            "value": {"minimum": 4.6},
            "evidence": evidence("4.6", "rating"),
        },
        "restaurant_rating": {
            "kind": "set",
            "value": {"minimum": 4.1},
            "evidence": evidence("4.1", "rating"),
        },
        "ranking": {
            "kind": "set",
            "value": {"mode": "default", "exclude_cheapest": True},
            "evidence": evidence("not cheapest", "subject"),
        },
    })
    assert patch.cuisine.value.cuisine == "Desserts"
    assert patch.spice.value.maximum == 2
    assert patch.dish_rating.value.minimum == 4.6
    assert patch.restaurant_rating.value.minimum == 4.1
    assert patch.ranking.value.exclude_cheapest is True

    with pytest.raises(ValidationError):
        tt.SpiceConstraint.model_validate({"minimum": 5, "maximum": 4})
    with pytest.raises(ValidationError):
        tt.SpiceConstraint.model_validate({})
    with pytest.raises(ValidationError):
        tt.BrowsePatch.model_validate({
            "dish_rating": {
                "kind": "set",
                "value": {"minimum": 4.6},
                "evidence": evidence("4.6", "money"),
            }
        })
    with pytest.raises(ValidationError):
        tt.BrowsePatch.model_validate({
            "ranking": {
                "kind": "set",
                "value": {"mode": "cheapest", "exclude_cheapest": True},
                "evidence": evidence("not cheapest", "subject"),
            }
        })

    schema = tt.MinimalTurnContext.model_json_schema()
    browse_schema = schema["$defs"]["BrowseContext"]["properties"]
    for field in ("cuisine", "topic_status", "spice", "dish_rating",
                  "restaurant_rating", "ranking", "excluded_cheapest_price", "legacy"):
        assert field in browse_schema
    docs = (CONTRACTS / "turn-v1.md").read_text("utf8")
    for field in (
        "BrowseTask", "spice", "min_spice", "max_spice", "cuisine", "topic_status",
        "min_dish_rating", "min_restaurant_rating", "exclude_cheapest",
        "excluded_cheapest_price", "structural proposal validity",
    ):
        assert field in docs
