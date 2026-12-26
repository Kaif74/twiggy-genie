"""Second independent P0/P1 review: pure contract and adapter boundaries."""
import json
from typing import get_args

import jsonschema
import pytest

from genie import turn_interpreter as ti
from genie import turn_types as tt
from tests.test_turn_contract_hardening import evidence, proposal, valid_arguments, wire


class RecordingAdapter:
    def __init__(self, response=None):
        self.calls = 0
        self.response = wire() if response is None else response

    def propose(self, request):
        self.calls += 1
        self.context = request.minimal_context
        return self.response


def assert_failure(value, code):
    assert isinstance(value, tt.InterpretationFailure)
    assert value.code == code


def cycle(kind):
    if kind == "dict":
        root = {}
        root["cycle"] = root
    elif kind == "list":
        root = []
        root.append(root)
    elif kind == "model":
        root = tt.MinimalTurnContext.model_construct()
        object.__setattr__(root, "browse", root)
    else:
        root = {}
        for _ in range(1000):
            root = {"nested": root}
    return root


@pytest.mark.parametrize("kind", ["dict", "list", "model", "depth"])
def test_hostile_typed_context_before_any_adapter(kind):
    ctx = tt.MinimalTurnContext().model_copy(update={"browse": cycle(kind)})
    adapter = RecordingAdapter()
    assert_failure(ti.interpret_turn("hello", ctx, adapter), "invalid_input")
    assert adapter.calls == 0


@pytest.mark.parametrize("kind", ["dict", "list", "model", "depth"])
def test_direct_evidence_and_adapter_corrupted_proposal(kind):
    corrupt = tt.ProposedTurnV1.model_validate(valid_arguments()).model_copy(
        update={"acts": [cycle(kind)]}
    )
    assert_failure(ti.verify_turn_evidence(corrupt, "hello"), "invalid_proposal")
    assert_failure(ti.interpret_turn("hello", None, RecordingAdapter(corrupt)), "invalid_proposal")


def test_acyclic_shared_typed_values_are_not_mistaken_for_cycles():
    turn = tt.ProposedTurnV1.model_validate(valid_arguments())
    shared = turn.acts[0]
    turn = turn.model_copy(update={"acts": (shared, shared)})
    decoded = ti.interpret_turn("hello", None, RecordingAdapter(turn))
    assert isinstance(decoded, tt.ProposedTurnV1)
    assert len(decoded.acts) == 2
    assert decoded.acts[0] == decoded.acts[1]


def test_huge_acyclic_expansion_is_bounded():
    value = []
    for _ in range(14):
        value = [value, value, value]
    turn = tt.ProposedTurnV1.model_validate(valid_arguments()).model_copy(
        update={"acts": value}
    )
    assert_failure(ti.verify_turn_evidence(turn, "hello"), "invalid_proposal")


@pytest.mark.parametrize("value", [[], {}, 1, None])
def test_make_failure_has_safe_defaults_for_nonstring_inputs(value):
    assert_failure(ti.make_failure(value), "invalid_response")
    assert ti.make_failure("timeout", stage=value).stage == "transport"


@pytest.mark.parametrize("value", ["", False, [], {}, {"name": "legacy", "arguments": "{}"}])
@pytest.mark.parametrize("representation", ["mapping", "raw"])
def test_nonnull_legacy_function_call_rejected(value, representation):
    envelope = wire(function_call=value)
    raw = json.dumps(envelope) if representation == "raw" else envelope
    assert_failure(ti.decode_wire_output(raw), "invalid_response")


def test_null_legacy_function_call_accepted():
    assert isinstance(ti.decode_wire_output(wire(function_call=None)), tt.ProposedTurnV1)


@pytest.mark.parametrize("representation", ["mapping", "escaped", "raw"])
@pytest.mark.parametrize("where", ["key", "value"])
def test_invalid_surrogate_in_ignored_envelope_metadata(representation, where):
    invalid = chr(0xD800)
    envelope = wire()
    envelope[invalid if where == "key" else "metadata"] = (
        "fixture" if where == "key" else invalid
    )
    raw = {
        "mapping": envelope,
        "escaped": json.dumps(envelope, ensure_ascii=True),
        "raw": json.dumps(envelope, ensure_ascii=False),
    }[representation]
    assert_failure(ti.decode_wire_output(raw), "invalid_encoding")


@pytest.mark.parametrize("representation", ["mapping", "escaped", "raw"])
def test_invalid_surrogate_in_proposal(representation):
    turn = valid_arguments(chr(0xDC00))
    raw = {
        "mapping": turn,
        "escaped": json.dumps(turn, ensure_ascii=True),
        "raw": json.dumps(turn, ensure_ascii=False),
    }[representation]
    assert_failure(ti.decode_proposal_json(raw), "invalid_encoding")


def test_valid_devanagari_and_supplementary_characters():
    quote = "नमस्ते 👋"
    args = valid_arguments(quote)
    for raw in (json.dumps(args), json.dumps(args, ensure_ascii=False)):
        assert isinstance(ti.decode_proposal_json(raw), tt.ProposedTurnV1)
    assert isinstance(
        ti.interpret_turn(quote, None, RecordingAdapter(wire(json.dumps(args)))),
        tt.ProposedTurnV1,
    )


# Exhaustive field-role parity across every clear slot, not just the seven
# initially reported roles. Same contract as the preceding local validator.
CLEAR_ROLE_FAMILIES = {
    "money": {"money", "correction", "negation", "action"},
    "subject": {"subject", "target", "correction", "negation", "action"},
    "quantity": {"quantity", "correction", "negation", "action"},
    "duration": {"time", "correction", "negation", "action"},
    "rating": {"rating", "correction", "negation", "action"},
    "venue": {"subject", "target", "correction", "negation", "action"},
    "diet": {"subject", "target", "correction", "negation", "action"},
    "ranking": {"subject", "rating", "scope", "correction", "negation", "action"},
    "cuisine": {"subject", "target", "correction", "negation", "action"},
    "spice": {"subject", "quantity", "correction", "negation", "action"},
    "dish_rating": {"rating", "correction", "negation", "action"},
    "restaurant_rating": {"rating", "correction", "negation", "action"},
}


@pytest.mark.parametrize("slot", CLEAR_ROLE_FAMILIES)
def test_each_clear_role_matches_published_schema_and_local_decoder(slot):
    schema = jsonschema.Draft202012Validator(tt.contract_schema_document())
    for role in get_args(tt.EvidenceRole):
        raw = proposal({
            "kind": "refine",
            "patches": {slot: {"kind": "clear", "evidence": evidence("clear", role)}},
            "evidence": evidence("clear", "action"),
        })
        allowed = role in CLEAR_ROLE_FAMILIES[slot]
        assert schema.is_valid(raw) is allowed, (slot, role)
        value = ti.interpret_turn("clear", None, RecordingAdapter(wire(json.dumps(raw))))
        assert isinstance(value, tt.ProposedTurnV1) is allowed, (slot, role)
        if not allowed:
            assert_failure(value, "invalid_proposal")


@pytest.mark.parametrize("label", ["Cafe\x00", "Cafe\x1f", "Cafe\n", "Cafe\x7f", chr(0xD800)])
def test_residual_venue_validation_precedes_projection(label):
    adapter = RecordingAdapter()
    ctx = {"browse": {"legacy": {"venues": [label]}}}
    assert_failure(ti.interpret_turn("hello", ctx, adapter), "invalid_input")
    assert adapter.calls == 0


@pytest.mark.parametrize("typed", [True, False])
def test_no_server_residual_reaches_adapter_and_canonical_context_survives(typed):
    original = {
        "browse": {
            "query": "desserts", "topic_status": "unavailable",
            "dish_rating": {"minimum": 4.8}, "restaurant_rating": {"minimum": 4.5},
            "spice": {"minimum": 0, "maximum": 2}, "ranking": {"exclude_cheapest": True},
            "legacy": {"minutes": 0, "city": "Delhi", "venues": ["Synthetic Cafe"],
                       "restaurant_id": "RTEST01", "history_mode": "usual", "exclude_last": True},
        },
    }
    ctx = tt.MinimalTurnContext.model_validate(original) if typed else original
    before = tt.MinimalTurnContext.model_validate(ctx).model_dump()
    adapter = RecordingAdapter()
    assert isinstance(ti.interpret_turn("hello", ctx, adapter), tt.ProposedTurnV1)
    assert adapter.calls == 1
    assert adapter.context.browse.legacy is None
    assert adapter.context.browse.dish_rating.minimum == 4.8
    assert adapter.context.browse.restaurant_rating.minimum == 4.5
    assert adapter.context.browse.spice.maximum == 2
    assert adapter.context.browse.ranking.exclude_cheapest
    assert adapter.context.browse.topic_status == "unavailable"
    assert tt.MinimalTurnContext.model_validate(ctx).model_dump() == before
    assert before["browse"]["legacy"]["minutes"] == 0
    assert before["browse"]["legacy"]["restaurant_id"] == "RTEST01"
    assert before["browse"]["legacy"]["history_mode"] == "usual"
