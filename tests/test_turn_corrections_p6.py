"""Consolidated P6 checked exporter, history/financial gate and bridge tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from genie import db as d
from genie import turn_reads as tr
from genie.browse import BrowseTask
from genie.catalog import Profile, catalogue
from genie.state_resolver import ReadPlanDecision, Resolution
from genie.turn_context import BrowseState, build_turn_context
from tests import turn_p2_fixtures as p


@pytest.mark.parametrize("scope", ["unit", "total", "remaining"])
def test_exclusive_bounds_normalize_once_across_all_money_scopes(scope):
    browse = BrowseState(
        money={
            "minimum": 180,
            "maximum": 250,
            "minimum_inclusive": False,
            "maximum_inclusive": False,
            "scope": scope,
        },
        add_on=(scope == "remaining"),
    )
    money = tr.legacy_browse_task(browse)["money"]
    assert (money["minimum"], money["maximum"], money["scope"]) == (181, 249, scope)


def test_empty_interval_negative_and_overflow_bounds_fail_explicitly():
    empty = BrowseState(
        money={
            "minimum": 159,
            "maximum": 160,
            "minimum_inclusive": False,
            "maximum_inclusive": False,
            "scope": "total",
        }
    )
    with pytest.raises(tr.UnsupportedLegacyFilter):
        tr.legacy_browse_task(empty)

    ctx = build_turn_context(p.snapshot())
    resolution = Resolution(
        decision=ReadPlanDecision(reason="browse_refine", browse=empty)
    )
    command = tr.prepare_read_turn(resolution, ctx)
    assert command.kind == "clarify"
    assert command.reason == "legacy_bridge_unsupported_filter"
    assert command.required_field == "money"

    corrupted = BrowseState.model_construct(
        **{
            **empty.model_dump(mode="python"),
            "money": {
                "minimum": -5, "maximum": 100, "scope": "total",
                "minimum_inclusive": True, "maximum_inclusive": True,
            },
        }
    )
    corrupted_resolution = Resolution.model_construct(
        decision=ReadPlanDecision.model_construct(
            reason="browse_refine", browse=corrupted
        )
    )
    assert tr.prepare_read_turn(corrupted_resolution, ctx).kind == "reject"


def test_fractional_ratings_and_ranking_roundtrip_without_integer_rounding():
    browse = BrowseState(
        ranking_mode="default",
        min_dish_rating=4.5,
        min_restaurant_rating=4.25,
        exclude_cheapest=False,
    )
    payload = tr.legacy_browse_task(browse)
    assert payload["min_dish_rating"] == 4.5
    assert payload["min_restaurant_rating"] == 4.25
    task = BrowseTask.model_validate(payload)
    assert task.min_dish_rating == 4.5
    assert task.min_restaurant_rating == 4.25
    roundtrip = build_turn_context(p.snapshot(state={"browse_context": payload}))
    assert roundtrip.browse_context.min_dish_rating == 4.5
    assert roundtrip.browse_context.ranking_mode is None

    unsupported_ranking = BrowseState(ranking_mode="fastest")
    with pytest.raises(tr.UnsupportedLegacyFilter):
        tr.legacy_browse_task(unsupported_ranking)
    command = tr.prepare_read_turn(
        Resolution(decision=ReadPlanDecision(reason="browse_refine", browse=unsupported_ranking)),
        build_turn_context(p.snapshot()),
    )
    assert command.kind == "clarify" and command.required_field == "subject"


def test_direct_and_guarded_export_match_actual_browse_task_parsing():
    raw = p.browse_raw(
        query="dosa",
        cuisine="South Indian",
        topic_status="unavailable",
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
        provenance={"query": "explicit", "money": "explicit"},
    )
    ctx = build_turn_context(p.snapshot(state={"browse_context": raw}))
    assert ctx.browse_context is not None
    payload = tr.legacy_browse_task(ctx.browse_context)
    assert payload == raw
    parsed = BrowseTask.model_validate(payload)
    assert parsed.min_dish_rating == 4.5
    assert parsed.money.maximum == 200

    command = tr.prepare_read_turn(
        Resolution(decision=ReadPlanDecision(
            reason="browse_refine", browse=ctx.browse_context
        )),
        ctx,
    )
    assert command.kind == "read_plan"
    assert BrowseTask.model_validate(command.legacy_browse_task()).query == "dosa"


def test_normalized_legacy_price_bounds_match_catalogue_eligibility():
    with d.transaction() as db:
        user, _ = d.make_user(
            db, Profile(city="Bengaluru", budget=1000, diet="nonveg").model_dump()
        )
        money = BrowseState(
            money={
                "minimum": 180, "maximum": 250,
                "minimum_inclusive": False, "maximum_inclusive": False,
                "scope": "unit",
            }
        )
        parsed = BrowseTask.model_validate(tr.legacy_browse_task(money))
        result = catalogue(
            db, user, min_price=parsed.money.minimum,
            max_price=parsed.money.maximum, limit=500,
        )
        ids = {
            dish_id for row in result["restaurants"]
            for dish_id in row["matching_dish_ids"]
        }
        assert ids
        assert all(180 < d.DISH[dish_id]["price"] < 250 for dish_id in ids)


def test_constructed_resolution_history_off_and_financial_decline_fail_closed():
    ctx = build_turn_context(p.snapshot())
    assert tr.prepare_read_turn(
        __import__("genie.state_resolver", fromlist=["Resolution"]).Resolution.model_construct(),
        ctx,
    ).kind == "reject"

    history_off = build_turn_context(p.snapshot(memory_enabled=False))
    history_plan = Resolution(decision=ReadPlanDecision(
        reason="browse_new", browse=BrowseState(history_mode="usual")
    ))
    assert tr.prepare_read_turn(history_plan, history_off).kind in ("reject", "clarify")

    pending = build_turn_context(
        p.snapshot(state={"pending": p.checkout_first_raw()})
    )
    assert pending.pending is not None
    decline = __import__("genie.state_resolver", fromlist=["resolve_state"]).resolve_state(
        p.proposal(p.decline()), pending, "no thanks"
    )
    assert tr.prepare_read_turn(decline, pending).kind in ("reject", "clarify")


def test_unsupported_duration_and_altered_context_fail_closed():
    ctx = build_turn_context(p.snapshot())
    duration = BrowseState(minimum_minutes=20)
    with pytest.raises(tr.UnsupportedLegacyFilter):
        tr.legacy_browse_task(duration)
    command = tr.prepare_read_turn(
        Resolution(decision=ReadPlanDecision(reason="browse_refine", browse=duration)),
        ctx,
    )
    assert command.kind == "clarify" and command.required_field == "time"

    corrupted = ctx.model_copy(update={"generation": True})
    assert tr.prepare_read_turn(
        Resolution(decision=ReadPlanDecision(
            reason="browse_new", browse=BrowseState(query="dosa")
        )),
        corrupted,
    ).kind == "reject"
    with pytest.raises((TypeError, ValidationError, ValueError)):
        tr.legacy_browse_task({"query": "dosa"})
