"""P6 pure read-only activation gate and lossless legacy browse bridge tests."""

from __future__ import annotations

import ast
import copy
from pathlib import Path

import pytest
from pydantic import ValidationError

from genie import turn_reads as tr
from genie.state_resolver import ReadPlanDecision, Resolution, resolve_state
from genie.turn_context import BrowseState, build_turn_context
from tests import turn_p2_fixtures as p
from tests.turn_p2_fixtures import (
    browse_raw,
    pending_answer,
    proposal,
    read_offer_raw,
    snapshot,
)
from tests.turn_p3_fixtures import mutate

ROOT = Path(__file__).resolve().parents[1]


def context_with_browse(**overrides):
    return build_turn_context(snapshot(state={"browse_context": browse_raw(**overrides)}))


def test_read_activation_defaults_off_and_explicit_modes_only():
    assert tr.read_mode({}) == "legacy"
    assert tr.read_mode({"GENIE_TURN_READS": ""}) == "legacy"
    assert tr.read_mode({"GENIE_TURN_READS": "off"}) == "legacy"
    assert tr.read_mode({"GENIE_TURN_READS": "legacy"}) == "legacy"
    assert tr.read_mode({"GENIE_TURN_READS": "shadow"}) == "shadow"
    assert tr.read_mode({"GENIE_TURN_READS": "active"}) == "active"
    assert tr.read_mode({"GENIE_TURN_READS": "ACTIVE"}) == "legacy"
    assert tr.read_activation_enabled({}) is False
    assert tr.read_activation_enabled({"GENIE_TURN_READS": "active"}) is True


def test_read_only_plans_clarify_ack_and_nonfinancial_decline_are_accepted():
    ctx = context_with_browse(
        query="dosa", quantity=2, topic_status="resolved",
        provenance={"query": "explicit"},
    )
    resolution = resolve_state(proposal(p.refine_act({"quantity": {"kind": "keep"}}, quote="same options")), ctx, "same options")
    command = tr.prepare_read_turn(resolution, ctx)
    assert command.kind == "read_plan"
    assert command.reason == "browse_refine"
    assert command.browse.query == "dosa"
    assert command.quantity == 2
    assert command.legacy_browse_task()["query"] == "dosa"
    assert command.writes_allowed is False
    assert "approval_token" not in command.model_dump()
    assert command.origin == ctx.origin
    assert command.context_digest == ctx.admission_digest

    clarify_ctx = build_turn_context(snapshot())
    clarify = resolve_state(proposal(p.budget_act(quote="change my budget")), clarify_ctx, "change my budget")
    command = tr.prepare_read_turn(clarify, clarify_ctx)
    assert command.kind == "clarify"
    assert command.required_field == "budget_scope"

    command = tr.prepare_read_turn(resolve_state(proposal(p.acknowledge("okay")), clarify_ctx, "okay"), clarify_ctx)
    assert command.kind == "ack"
    command = tr.prepare_read_turn(resolve_state(proposal(p.decline()), clarify_ctx, "no thanks"), clarify_ctx)
    assert command.kind == "decline"
    assert command.writes_allowed is False
    # No standalone shape is a read or acknowledgement authority.
    fabricated = Resolution(decision=ReadPlanDecision(reason="browse_refine", browse=ctx.browse_context))
    assert tr.prepare_read_turn(fabricated, ctx).kind == "reject"


def test_mutation_and_financial_pending_resolutions_are_rejected_by_read_only_gate():
    ctx = build_turn_context(snapshot())
    write_plan = mutate(
        "budget_change",
        budget_scope="order_hard_cap",
        budget_change="set",
        budget_amount=1000,
    )
    command = tr.prepare_read_turn(write_plan, ctx)
    assert command.kind == "reject"
    assert command.reason == "read_only_activation_rejects_mutation"
    assert command.browse is None

    blocked = Resolution(decision=__import__("genie.state_resolver", fromlist=["WouldMutateDecision"]).WouldMutateDecision(
        reason="pending_accepted_legacy",
        operation="legacy_pending_answer",
        status="blocked",
        blocked_reason="legacy_capability_authority_required",
        preconditions=("legacy_capability_validation",),
    ))
    command = tr.prepare_read_turn(blocked, ctx)
    assert command.kind == "reject"
    assert command.reason == "read_only_activation_rejects_mutation"

    # Read offer acceptance remains read-only.
    offer_ctx = build_turn_context(
        snapshot(
            state={
                "pending": read_offer_raw(),
                "browse_context": browse_raw(query="dosa", spend=249),
            }
        )
    )
    # Build a valid read offer via the P2 resolver so the resolution is realistic.
    from tests.turn_p2_fixtures import utterance_for

    prop = proposal(pending_answer("accept", quote="yes"))
    resolution = resolve_state(prop, offer_ctx, utterance_for(prop))
    command = tr.prepare_read_turn(resolution, offer_ctx)
    assert command.kind == "read_plan"
    assert command.reason == "read_offer_accepted"
    assert command.purpose == "browse"
    assert command.writes_allowed is False


def test_legacy_browse_mapping_is_lossless_roundtrip_and_preserves_all_filters():
    raw_browse = browse_raw(
        query="dosa",
        topic_status="unavailable",
        cuisine="South Indian",
        restaurant="Dosa Cafe 21",
        spend=200,
        money={"minimum": 100, "maximum": 200, "scope": "total"},
        add_on=True,
        quantity=2,
        spice="spicy",
        language="hi",
        lowest_total=120,
        minutes=30,
        min_spice=4,
        max_spice=5,
        min_dish_rating=4.5,
        min_restaurant_rating=4.2,
        rating_pending=None,
        exclude_cheapest=True,
        excluded_cheapest_price=130,
        diet="veg",
        city="Delhi",
        restaurant_id="R1",
        excluded_restaurant="R2",
        excluded_dish="biryani",
        history_mode="usual",
        exclude_last=True,
        venues=["Dosa Cafe 21"],
        provenance={
            "query": "explicit",
            "cuisine": "explicit",
            "spice": "explicit",
            "min_dish_rating": "explicit",
            "min_restaurant_rating": "explicit",
            "exclude_cheapest": "explicit",
            "money": "explicit",
        },
    )
    raw_state = {"browse_context": raw_browse}
    before = copy.deepcopy(raw_state)
    ctx = build_turn_context(snapshot(state=raw_state))
    payload = tr.legacy_browse_task(ctx.browse_context)
    assert raw_state == before
    assert payload == raw_browse

    # Feed the bridge payload back through the projection: dual-reader identity.
    roundtrip = build_turn_context(snapshot(state={"browse_context": payload}))
    assert roundtrip.browse_context.model_dump(mode="json") == ctx.browse_context.model_dump(
        mode="json"
    )
    assert roundtrip.browse_context.max_dish_rating is None
    assert roundtrip.browse_context.max_restaurant_rating is None
    assert roundtrip.browse_context.ranking_mode is None
    assert roundtrip.browse_context.cuisine == "South Indian"
    assert roundtrip.browse_context.topic_status == "unavailable"
    assert roundtrip.browse_context.min_spice == 4 and roundtrip.browse_context.max_spice == 5
    assert roundtrip.browse_context.min_dish_rating == 4.5
    assert roundtrip.browse_context.min_restaurant_rating == 4.2
    assert roundtrip.browse_context.exclude_cheapest is True
    assert roundtrip.browse_context.excluded_cheapest_price == 130


def test_extended_p1_only_filters_fail_closed_in_legacy_bridge():
    ctx = build_turn_context(snapshot())
    extended = BrowseState.model_construct(
        query="dosa",
        topic_status="resolved",
        cuisine="",
        restaurant="",
        spend=None,
        money=None,
        add_on=False,
        quantity=1,
        spice="any",
        language="en",
        lowest_total=None,
        minutes=None,
        min_spice=None,
        max_spice=None,
        min_dish_rating=None,
        max_dish_rating=4.0,
        min_restaurant_rating=None,
        max_restaurant_rating=None,
        rating_pending=None,
        exclude_cheapest=False,
        ranking_mode=None,
        excluded_cheapest_price=None,
        diet=None,
        city=None,
        restaurant_id=None,
        excluded_restaurant=None,
        excluded_dish=None,
        history_mode=None,
        exclude_last=False,
        venues=(),
        provenance=(),
    )
    ctx = build_turn_context(snapshot(state={"browse_context": extended.model_dump(mode="json")}))
    resolution = resolve_state(proposal(p.refine_act({"quantity": {"kind": "keep"}})), ctx, "refine")
    command = tr.prepare_read_turn(resolution, ctx)
    assert command.kind == "clarify"
    assert command.reason == "legacy_bridge_unsupported_filter"
    assert command.required_field == "rating"


def test_read_activation_module_is_pure_and_has_no_execution_or_network_surface():
    allowed = {
        "__future__", "copy", "os", "re", "typing", "pydantic",
        "genie.turn_types", "genie.turn_context", "genie.state_resolver",
        "genie.browse_ranking", "genie.duration", "genie.money", "genie.read_topics", "genie.cart_actions",
    }
    tree = ast.parse((ROOT / "genie" / "turn_reads.py").read_text("utf8"))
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
        "genie.app", "genie.browse", "genie.pending",
    } & set(imports))
    for name in ("execute", "write", "mutate", "place_order", "call_tool"):
        assert not hasattr(tr, name)
    with pytest.raises(ValidationError):
        tr.ReadTurnCommand(
            kind="read_plan",
            reason="browse_new",
            writes_allowed=True,
        )
