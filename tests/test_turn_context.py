"""P2 pure immutable turn-context projection, legacy compatibility and isolation."""

from __future__ import annotations

import ast
import copy
import socket
from pathlib import Path

import pytest
from pydantic import ValidationError

from genie import turn_types as tt
from genie.turn_context import (
    ClarificationQuestionV3,
    ImmutableTurnContext,
    build_turn_context,
)
from tests.turn_p2_fixtures import (
    browse_raw,
    budget_question_raw,
    card,
    card_candidate,
    field_evidence,
    line_candidate,
    own_line,
    read_offer_raw,
    result_set,
    snapshot,
    v2_pending_cases,
    v3_raw,
)

ROOT = Path(__file__).resolve().parents[1]


def test_build_turn_context_projects_legacy_state_immutably_and_minimal_context_is_private():
    raw = snapshot(
        state={
            "browse_context": browse_raw(
                query="",
                cuisine="Desserts",
                spend=99,
                money={"minimum": None, "maximum": 99, "scope": "total"},
                quantity=2,
                minutes=30,
                min_dish_rating=4.5,
                diet="veg",
                provenance={
                    "query": "explicit",
                    "cuisine": "explicit",
                    "money": "explicit",
                    "spend": "explicit",
                    "quantity": "explicit",
                    "minutes": "explicit",
                    "min_dish_rating": "explicit",
                    "diet": "explicit",
                },
            ),
            "browse_personalization_epoch": 0,
            "result_set": result_set(
                options=("D0505", "D0522"),
                quantity=2,
                spend=99,
                expires=1200.0,
                personalization_epoch=0,
            ),
            "retired_dish_ids": ["D0999", "D0505", "not-an-id", "D0999"],
            "pending_personalization_epoch": None,
        },
        visible_cards=[
            card("D0505", "Vada Pav", "Dosa Cafe 21", 92, 20, quantity=2),
            card("D0522", "Masala Dosa", "Dosa Cafe 21", 140, 25, quantity=2),
        ],
        own_lines=[own_line("line-1", "D0505", "Vada Pav", 2, 184)],
    )
    before = copy.deepcopy(raw)

    ctx = build_turn_context(raw)

    assert raw == before
    assert isinstance(ctx, ImmutableTurnContext)
    assert ctx.generation == 1
    assert ctx.cart_revision == 2
    assert ctx.browse_context is not None
    assert ctx.browse_context.cuisine == "Desserts"
    assert ctx.browse_context.money.maximum == 99
    assert ctx.browse_context.quantity == 2
    assert ctx.browse_context.minutes == 30
    assert ctx.browse_context.min_dish_rating == 4.5
    assert ctx.browse_personalization_epoch == 0
    assert ctx.result_set is not None
    assert ctx.result_set.options == ("D0505", "D0522")
    assert ctx.result_set.quantity == 2
    assert ctx.result_set.expires == 1200.0
    assert ctx.retired_dish_ids == ("D0999", "D0505")
    assert [item.alias for item in ctx.visible_options] == ["O1", "O2"]
    assert [item.line_id for item in ctx.visible_own_lines] == ["line-1"]

    with pytest.raises(ValidationError):
        ctx.generation = 2
    with pytest.raises(ValidationError):
        ctx.browse_context.query = "changed"
    with pytest.raises((AttributeError, TypeError, ValidationError)):
        ctx.result_set.options += ("D9999",)
    with pytest.raises(ValidationError):
        ctx.visible_own_lines[0].quantity = 3

    minimal = ctx.minimal_context()
    assert isinstance(minimal, tt.MinimalTurnContext)
    assert minimal.browse is not None
    assert minimal.browse.query == ""
    assert minimal.browse.cuisine == "Desserts"
    assert minimal.browse.topic_status == "resolved"
    assert minimal.browse.money.maximum == 99
    assert minimal.browse.quantity == 2
    assert minimal.browse.duration.maximum_minutes == 30
    assert minimal.browse.dish_rating.minimum == 4.5
    assert minimal.browse.rating is None
    assert minimal.browse.diet == "veg"
    assert minimal.visible_options[0].alias == "O1"
    assert minimal.visible_options[0].label == "Vada Pav"
    assert minimal.visible_options[0].quantity == 2
    assert minimal.visible_own_lines[0].alias == "L1"
    assert minimal.visible_own_lines[0].line_total == 184
    assert minimal.pending is None

    dumped = minimal.model_dump_json()
    for secret in ("u1", "scope-a", "rs-1", "D0505", "line-1", "D0999"):
        assert secret not in dumped


@pytest.mark.parametrize("name,raw_pending", v2_pending_cases())
def test_v2_pending_shapes_are_preserved_exactly_and_never_leak_tokens_to_minimal(name, raw_pending):
    raw = snapshot(
        state={"pending": raw_pending, "pending_personalization_epoch": 0},
        own_lines=[own_line("l1", "D0505", "Vada Pav"), own_line("l2", "D0522", "Dosa")],
    )
    before = copy.deepcopy(raw)

    ctx = build_turn_context(raw)

    assert raw == before
    assert ctx.pending is not None
    assert ctx.pending_issue is None
    assert ctx.pending.model_dump(mode="json") == raw_pending
    assert ctx.pending.version == 2
    minimal = ctx.minimal_context()
    assert minimal.pending is None
    dumped = minimal.model_dump_json()
    for secret in ("tok-secret", "confirm-secret", "second-secret", "u1", "l1", "D0505"):
        assert secret not in dumped


def test_v2_read_offer_with_embedded_legacy_browse_task_preserves_exact_shape():
    task = browse_raw(
        query="dosa",
        spend=249,
        money={"minimum": None, "maximum": 249, "scope": "total"},
        provenance={"query": "explicit", "money": "explicit"},
    )
    raw_pending = read_offer_raw(
        query="dosa",
        browse_spend=249,
        browse_task=task,
    )
    ctx = build_turn_context(snapshot(state={"pending": raw_pending}))
    assert ctx.pending is not None
    assert ctx.pending.model_dump(mode="json") == raw_pending


@pytest.mark.parametrize(
    "raw_pending,expected_issue",
    [
        ({**read_offer_raw(), "version": 1}, "invalid"),
        ({**read_offer_raw(), "version": 4}, "invalid"),
        ({**read_offer_raw(), "version": "2"}, "invalid"),
        ({**read_offer_raw(), "kind": "unknown_kind"}, "invalid"),
        ({**read_offer_raw(), "approval_token": "forged"}, "invalid"),
        (read_offer_raw(expires_at=999.0), "expired"),
        (read_offer_raw(actor="foreign"), "stale_scope"),
        (read_offer_raw(cart="foreign-cart"), "stale_scope"),
        (read_offer_raw(revision=1), "stale_cart_revision"),
        (read_offer_raw(purpose="additional", limit=None, available=None), "invalid"),
        (budget_question_raw(args={**budget_question_raw()["args"], "expected_revision": 1}), "invalid"),
        (budget_question_raw(args={**budget_question_raw()["args"], "cart_id": "other"}), "invalid"),
        ({"version": 2, "kind": "checkout_first", "actor": "u1"}, "invalid"),
        ("not-a-dict", "invalid"),
    ],
)
def test_malformed_unknown_foreign_or_expired_pending_is_dropped(raw_pending, expected_issue):
    raw = snapshot(state={"pending": raw_pending})
    before = copy.deepcopy(raw)

    ctx = build_turn_context(raw)

    assert raw == before
    assert ctx.pending is None
    assert ctx.pending_issue == expected_issue
    assert ctx.minimal_context().pending is None


@pytest.mark.parametrize(
    "raw_result,expected_issue",
    [
        ({**result_set(), "extra": True}, "invalid"),
        (result_set(options=("D0505", "D0505")), "invalid"),
        (result_set(options=()), "invalid"),
        (result_set(options=("BAD",)), "invalid"),
        (result_set(expires=999.0), "expired"),
        (result_set(expires=1000.0), "expired"),
        (result_set(expires=1300.1), "invalid"),
        (result_set(generation=0), "stale_generation"),
        (result_set(cart_revision=1), "stale_cart_revision"),
        (result_set(frame=browse_raw(unknown_field=True)), "invalid"),
    ],
)
def test_malformed_expired_or_stale_result_set_cannot_gain_authority(raw_result, expected_issue):
    raw = snapshot(
        state={"result_set": raw_result},
        visible_cards=[card("D0505", "Vada Pav", "Dosa Cafe 21", 92, 20)],
    )
    before = copy.deepcopy(raw)

    ctx = build_turn_context(raw)

    assert raw == before
    assert ctx.result_set is None
    assert ctx.result_issue == expected_issue
    assert ctx.visible_options == ()


def test_personalization_epoch_and_disabled_memory_invalidate_derived_context():
    state = {
        "browse_context": browse_raw(cuisine="Desserts"),
        "browse_personalization_epoch": 1,
        "result_set": result_set(personalization_epoch=1),
        "pending": read_offer_raw(),
        "pending_personalization_epoch": 1,
    }
    stale = build_turn_context(snapshot(state=state, memory_epoch=2))
    assert stale.browse_context is None and stale.browse_issue == "stale_epoch"
    assert stale.result_set is None and stale.result_issue == "stale_epoch"
    assert stale.pending is None and stale.pending_issue == "stale_epoch"

    disabled = build_turn_context(snapshot(state=state, memory_enabled=False))
    assert disabled.browse_context is None and disabled.browse_issue == "disabled_memory"
    assert disabled.result_set is None and disabled.result_issue == "disabled_memory"
    assert disabled.pending is None and disabled.pending_issue == "disabled_memory"

    current = build_turn_context(snapshot(state=state, memory_epoch=1))
    assert current.browse_context is not None
    assert current.result_set is not None
    assert current.pending is not None


def test_legacy_venues_are_validated_and_residual_state_is_not_provider_visible():
    for bad in ("Cafe\x00", "Cafe\n", "Cafe\x7f", chr(0xD800)):
        ctx = build_turn_context(
            snapshot(
                state={"browse_context": browse_raw(query="dosa", venues=[bad])}
            )
        )
        assert ctx.browse_context is None
        assert ctx.browse_issue == "invalid"

    raw = snapshot(
        state={
            "browse_context": browse_raw(
                query="dosa",
                cuisine="South Indian",
                topic_status="unavailable",
                spend=200,
                minutes=0,
                city="Delhi",
                venues=["Synthetic Cafe"],
                history_mode="usual",
                exclude_last=True,
                restaurant_id="RTEST01",
                min_dish_rating=4.5,
                min_restaurant_rating=4.2,
                min_spice=0,
                max_spice=2,
                exclude_cheapest=True,
            )
        }
    )
    ctx = build_turn_context(raw)
    assert ctx.browse_context is not None
    assert ctx.browse_context.venues == ("Synthetic Cafe",)
    assert ctx.browse_context.minutes == 0
    minimal = ctx.minimal_context()
    assert minimal.browse is not None
    assert minimal.browse.legacy is None
    assert minimal.browse.cuisine == "South Indian"
    assert minimal.browse.topic_status == "unavailable"
    assert minimal.browse.dish_rating.minimum == 4.5
    assert minimal.browse.restaurant_rating.minimum == 4.2
    assert minimal.browse.spice.maximum == 2
    assert minimal.browse.ranking.exclude_cheapest is True
    dumped = minimal.model_dump_json()
    for residual in ("Synthetic Cafe", "RTEST01", "Delhi", "usual"):
        assert residual not in dumped


def test_invalid_legacy_browse_and_epoch_values_are_dropped_fail_closed():
    invalid = build_turn_context(
        snapshot(
            state={
                "browse_context": browse_raw(query="x" * 200),
                "browse_personalization_epoch": "old",
            }
        )
    )
    assert invalid.browse_context is None
    assert invalid.browse_issue == "invalid"

    malformed_epoch = build_turn_context(
        snapshot(
            state={
                "browse_context": browse_raw(cuisine="Desserts"),
                "browse_personalization_epoch": "not-an-int",
            }
        )
    )
    assert malformed_epoch.browse_context is None
    assert malformed_epoch.browse_issue == "stale_epoch"


def _v3_card_pending_raw(**overrides):
    raw = v3_raw(
        candidates=[
            card_candidate("O1", "D0505", "Vada Pav", "Dosa Cafe 21", 92, 20),
            card_candidate("O2", "D0522", "Masala Dosa", "Dosa Cafe 21", 140, 25),
        ],
        origin_result=result_set(expires=1200.0),
    )
    raw.update(overrides)
    return raw


def test_v3_clarification_projects_only_current_scoped_question_and_safe_hint():
    raw_pending = _v3_card_pending_raw()
    raw = snapshot(
        state={"pending": raw_pending},
        visible_cards=[
            card("D0505", "Vada Pav", "Dosa Cafe 21", 92, 20),
            card("D0522", "Masala Dosa", "Dosa Cafe 21", 140, 25),
        ],
    )
    before = copy.deepcopy(raw)

    ctx = build_turn_context(raw)

    assert raw == before
    assert ctx.pending_issue is None
    assert isinstance(ctx.pending, ClarificationQuestionV3)
    assert ctx.pending.version == 3
    assert ctx.pending.kind == "which_card"
    assert ctx.pending.requested_field == "card"
    assert [c.alias for c in ctx.pending.candidates] == ["O1", "O2"]
    minimal = ctx.minimal_context()
    assert minimal.pending is not None
    assert minimal.pending.kind == "which_card"
    assert minimal.pending.missing_field == "card"
    dumped = minimal.model_dump_json()
    for secret in ("q3_", "u1", "scope-a", "D0505", "rs-1"):
        assert secret not in dumped
    schema_text = str(ClarificationQuestionV3.model_json_schema())
    for forbidden in ("approval_token", "confirmation_id", "budget_approval", "utterance", "quote"):
        assert forbidden not in schema_text


@pytest.mark.parametrize(
    "kind,requested_field,original_intent,fields_value,candidates,origin_result,own_lines",
    [
        (
            "which_card", "card", "add",
            {"quantity": None, "quantity_operation": None, "budget_scope": None,
             "budget_change": None, "budget_amount": None},
            [
                card_candidate("O1", "D0505", "Vada Pav", "Dosa Cafe 21", 92, 20),
                card_candidate("O2", "D0522", "Masala Dosa", "Dosa Cafe 21", 140, 25),
            ],
            result_set(expires=1200.0),
            [],
        ),
        (
            "which_owned_line", "line", "set_total",
            {"quantity": 3, "quantity_operation": "set_total", "budget_scope": None,
             "budget_change": None, "budget_amount": None},
            [
                line_candidate("L1", "line-1", "D0505", "Vada Pav", line_total=92),
                line_candidate("L2", "line-2", "D0522", "Masala Dosa", line_total=140),
            ],
            None,
            [
                own_line("line-1", "D0505", "Vada Pav", 1, 92),
                own_line("line-2", "D0522", "Masala Dosa", 1, 140),
            ],
        ),
        (
            "which_quantity", "quantity", "set_total",
            {"quantity": None, "quantity_operation": "set_total", "budget_scope": None,
             "budget_change": None, "budget_amount": None},
            [],
            None,
            [],
        ),
        (
            "which_quantity_operation", "quantity_operation", "quantity_change",
            {"quantity": 3, "quantity_operation": None, "budget_scope": None,
             "budget_change": None, "budget_amount": None},
            [],
            None,
            [],
        ),
        (
            "which_budget_scope", "budget_scope", "budget_change",
            {"quantity": None, "quantity_operation": None, "budget_scope": None,
             "budget_change": "set", "budget_amount": 1000},
            [],
            None,
            [],
        ),
        (
            "which_budget_amount", "budget_amount", "budget_change",
            {"quantity": None, "quantity_operation": None, "budget_scope": "order_hard_cap",
             "budget_change": "set", "budget_amount": None},
            [],
            None,
            [],
        ),
        (
            "confirm_clear_own", "confirmation", "clear_own",
            {"quantity": None, "quantity_operation": None, "budget_scope": None,
             "budget_change": None, "budget_amount": None},
            [
                line_candidate("L1", "line-1", "D0505", "Vada Pav", line_total=92),
                line_candidate("L2", "line-2", "D0522", "Masala Dosa", line_total=140),
            ],
            None,
            [
                own_line("line-1", "D0505", "Vada Pav", 1, 92),
                own_line("line-2", "D0522", "Masala Dosa", 1, 140),
            ],
        ),
    ],
)
def test_all_seven_v3_nonfinancial_kinds_are_strict_and_projectable(
    kind, requested_field, original_intent, fields_value, candidates,
    origin_result, own_lines,
):
    raw_pending = v3_raw(
        kind=kind,
        requested_field=requested_field,
        original_intent=original_intent,
        fields_value=fields_value,
        field_evidence_value=[field_evidence("action", f"action={original_intent}")],
        candidates=candidates,
        origin_result=origin_result,
    )
    raw = snapshot(
        state={"pending": raw_pending},
        visible_cards=[
            card("D0505", "Vada Pav", "Dosa Cafe 21", 92, 20),
            card("D0522", "Masala Dosa", "Dosa Cafe 21", 140, 25),
        ],
        own_lines=own_lines,
    )
    ctx = build_turn_context(raw)
    assert ctx.pending_issue is None
    assert isinstance(ctx.pending, ClarificationQuestionV3)
    assert ctx.pending.kind == kind
    assert ctx.pending.requested_field == requested_field
    assert ctx.minimal_context().pending.kind == kind
    assert ctx.minimal_context().pending.missing_field == requested_field


@pytest.mark.parametrize(
    "overrides,expected_issue",
    [
        ({"view_scope_hash": "scope-b"}, "stale_scope"),
        ({"actor": "u2"}, "stale_scope"),
        ({"cart": "cart-b"}, "stale_scope"),
        ({"generation": 2}, "stale_generation"),
        ({"expected_cart_revision": 3}, "stale_cart_revision"),
        ({"expires_at": 1300.0}, "invalid"),
        ({"expires_at": 1000.0}, "invalid"),
        ({"expires_at": 999.0}, "invalid"),
        ({"attempts": 4}, "invalid"),
        ({"history_epoch": 1}, "stale_epoch"),
        ({"approval_token": "forged"}, "invalid"),
        ({"fields": {**v3_raw()["fields"], "extra": 1}}, "invalid"),
    ],
)
def test_v3_pending_scope_expiry_attempts_and_extra_fields_fail_closed(overrides, expected_issue):
    raw = snapshot(state={"pending": _v3_card_pending_raw(**overrides)})
    ctx = build_turn_context(raw)
    assert ctx.pending is None
    assert ctx.pending_issue == expected_issue


def test_v3_pending_disabled_memory_and_candidate_proof_mismatch_are_rejected():
    expired = build_turn_context(
        snapshot(now=1300.0, state={"pending": _v3_card_pending_raw()})
    )
    assert expired.pending is None
    assert expired.pending_issue == "expired"

    raw_pending = _v3_card_pending_raw(history_epoch=0)
    disabled = build_turn_context(
        snapshot(state={"pending": raw_pending}, memory_enabled=False)
    )
    assert disabled.pending is None
    assert disabled.pending_issue == "disabled_memory"

    forged = _v3_card_pending_raw(
        candidates=[
            card_candidate("O1", "D9999", "Vada Pav", "Dosa Cafe 21", 92, 20),
            card_candidate("O2", "D0522", "Masala Dosa", "Dosa Cafe 21", 140, 25),
        ]
    )
    ctx = build_turn_context(snapshot(state={"pending": forged}))
    assert ctx.pending is None
    assert ctx.pending_issue == "invalid"

    line_pending = v3_raw(
        kind="which_owned_line",
        original_intent="set_total",
        requested_field="line",
        fields_value={
            "quantity": 3,
            "quantity_operation": "set_total",
            "budget_scope": None,
            "budget_change": None,
            "budget_amount": None,
        },
        candidates=[
            line_candidate("L1", "line-1", "D0505", "Vada Pav"),
            line_candidate("L2", "line-2", "D0522", "Masala Dosa"),
        ],
        origin_result=None,
    )
    forged_line = build_turn_context(
        snapshot(
            state={"pending": line_pending},
            own_lines=[own_line("line-1", "D0505", "Vada Pav")],
        )
    )
    assert forged_line.pending is None
    assert forged_line.pending_issue == "invalid"


def test_focus_and_retired_tombstones_are_typed_bounded_and_expiring():
    focus = {
        "kind": "read",
        "result_set_id": "rs-1",
        "scope_key": "scope-a",
        "generation": 1,
        "cart_revision": 2,
        "issued_revision": 5,
        "expires_at": 1200.0,
        "personalization_epoch": None,
    }
    state = {
        "result_set": result_set(),
        "focus": focus,
        "retired_dish_ids": [f"D{i:04d}" for i in range(150)],
    }
    raw = snapshot(
        state=state,
        visible_cards=[card("D0505"), card("D0522", "Masala Dosa", price=140)],
    )
    before = copy.deepcopy(raw)
    ctx = build_turn_context(raw)
    assert raw == before
    assert ctx.focus is not None and ctx.focus.kind == "read"
    assert ctx.focus_issue is None
    assert len(ctx.retired_dish_ids) == 100
    assert ctx.retired_dish_ids[0] == "D0050"

    expired = build_turn_context(
        snapshot(
            state={**state, "focus": {**focus, "expires_at": 999.0}},
            visible_cards=[card("D0505"), card("D0522", "Masala Dosa", price=140)],
        )
    )
    assert expired.focus is None and expired.focus_issue == "expired"

    stale = build_turn_context(
        snapshot(
            state={**state, "focus": {**focus, "cart_revision": 1}},
            visible_cards=[card("D0505"), card("D0522", "Masala Dosa", price=140)],
        )
    )
    assert stale.focus is None and stale.focus_issue == "stale_cart_revision"

    mismatched_result = build_turn_context(
        snapshot(
            state={**state, "focus": {**focus, "result_set_id": "other"}},
            visible_cards=[card("D0505"), card("D0522", "Masala Dosa", price=140)],
        )
    )
    assert mismatched_result.focus is None
    assert mismatched_result.focus_issue == "stale_scope"


def test_admitted_snapshot_authority_is_strict_and_visible_metadata_is_bounded():
    invalid = snapshot()
    invalid["generation"] = True
    with pytest.raises((ValidationError, ValueError)):
        build_turn_context(invalid)

    too_many = snapshot(
        state={"result_set": result_set(options=("D0505", "D0522", "D0523"))},
        visible_cards=[card("D0505"), card("D0522"), card("D0523"), card("D0524")],
    )
    with pytest.raises((ValidationError, ValueError)):
        build_turn_context(too_many)


def test_pure_p2_modules_have_no_forbidden_imports_or_production_references(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    ctx = build_turn_context(snapshot())
    assert isinstance(ctx, ImmutableTurnContext)

    allowed = {
        "__future__",
        "copy",
        "dataclasses",
        "hashlib",
        "json",
        "math",
        "re",
        "typing",
        "unicodedata",
        "pydantic",
        "genie.turn_types",
        "genie.turn_context",
        "genie.turn_interpreter",
    }
    for name in ("turn_context.py", "state_resolver.py"):
        path = ROOT / "genie" / name
        assert path.exists(), f"missing pure P2 module {name}"
        tree = ast.parse(path.read_text("utf8"))
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if getattr(node, "level", 0):
                    module = "genie." + module
                imports.append(module)
        assert set(imports) <= allowed, (name, sorted(set(imports) - allowed))
        forbidden = {
            "socket", "httpx", "requests", "urllib", "sqlalchemy",
            "langgraph", "subprocess", "genie.db", "genie.commerce",
            "genie.browse", "genie.pending", "genie.agent", "genie.tools",
            "genie.app", "genie.catalog", "genie.money", "genie.intent",
        }
        assert not (forbidden & set(imports)), (name, sorted(forbidden & set(imports)))

    pure_names = {
        "turn_types.py", "turn_interpreter.py", "turn_context.py",
        "state_resolver.py", "turn_compiler.py", "turn_shadow.py",
        "turn_integration.py", "turn_reads.py", "turn_actions.py",
        "turn_scenarios.py",
    }
    for path in (ROOT / "genie").glob("*.py"):
        if path.name in pure_names:
            continue
        source = path.read_text("utf8")
        for module in (
            "turn_context", "state_resolver", "turn_compiler",
            "turn_shadow", "turn_integration", "turn_reads", "turn_actions",
        ):
            if path.name == "conversation_runtime.py" and module in {
                "turn_types", "turn_interpreter", "turn_context", "state_resolver",
                "turn_compiler", "turn_reads", "turn_actions",
            }:
                continue
            if path.name in {"agent.py", "chat_replay.py"} and module == "turn_integration":
                continue
            assert module not in source, (path.name, module)
