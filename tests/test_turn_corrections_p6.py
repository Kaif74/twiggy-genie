"""Consolidated P6 checked exporter, history/financial gate and bridge tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from genie import db as d
from genie import turn_reads as tr
from genie.browse import BrowseTask
from genie.catalog import Profile, catalogue
from genie.state_resolver import ReadPlanDecision, Resolution, resolve_state
from genie.turn_context import BrowseState, build_turn_context
from tests import turn_p2_fixtures as p


def canonical_refinement(ctx):
    return resolve_state(p.proposal(p.refine_act({"quantity": {"kind": "keep"}})), ctx, "refine")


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

    ctx = build_turn_context(p.snapshot(state={"browse_context": empty.model_dump(mode="json")}))
    resolution = canonical_refinement(ctx)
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
    ctx = build_turn_context(p.snapshot(state={"browse_context": unsupported_ranking.model_dump(mode="json")}))
    command = tr.prepare_read_turn(canonical_refinement(ctx), ctx)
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

    command = tr.prepare_read_turn(canonical_refinement(ctx), ctx)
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
    duration_ctx = build_turn_context(p.snapshot(state={"browse_context": duration.model_dump(mode="json")}))
    command = tr.prepare_read_turn(canonical_refinement(duration_ctx), duration_ctx)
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


@pytest.mark.parametrize("fixture", [p.budget_question_raw, p.checkout_first_raw, p.checkout_second_raw])
@pytest.mark.parametrize("overrides", [{}, {"expires_at": 999.0}, {"revision": 1}, {"actor": "u2"}, {"version": 999}])
def test_financial_pending_declines_remain_legacy_even_when_projection_rejects(fixture, overrides):
    ctx = build_turn_context(p.snapshot(state={"pending": fixture(**overrides)}))
    resolution = resolve_state(p.proposal(p.decline()), ctx, "no thanks")
    result = tr.prepare_read_turn(resolution, ctx)
    assert result.kind == "reject"
    assert result.reason == "legacy_financial_pending_requires_established_path"


def test_read_offer_canonical_origin_and_all_metadata_bound_to_current_context():
    state = {"pending": p.read_offer_raw(), "browse_context": p.browse_raw(query="dosa", spend=249)}
    ctx = build_turn_context(p.snapshot(state=state))
    resolution = resolve_state(p.proposal(p.pending_answer("accept", "yes")), ctx, "yes")
    command = tr.prepare_read_turn(resolution, ctx)
    assert command.kind == "read_plan" and command.limit == 250 and command.browse_spend == 250
    assert command.context_digest == ctx.admission_digest
    assert command.origin == ctx.origin
    assert command.writes_allowed is False
    for changes in (
        {"actor": "u2", "cart": "u2", "scope_key": "scope-b"},
        {"chat_revision": 6, "cart_revision": 3},
        {"generation": 2}, {"memory_epoch": 2}, {"profile_version": 2},
        {"request_digest": "different", "request_key": "different"},
    ):
        foreign = build_turn_context(p.snapshot(state=state, **changes))
        assert tr.prepare_read_turn(resolution, foreign).kind == "reject"
    for patch in (
        {"limit": 1000}, {"available": 999}, {"browse_spend": 999}, {"quantity": 3},
        {"allow_other_dish": True}, {"purpose": "additional"},
    ):
        forged = resolution.model_copy(update={"decision": resolution.decision.model_copy(update=patch)})
        assert tr.prepare_read_turn(forged, ctx).kind == "reject"
    with pytest.raises(ValueError):
        command.model_copy(update={"browse": BrowseState(query="forged")}).legacy_browse_task()


def test_additional_offer_requires_authoritative_current_cart_capacity():
    state = {"pending": p.read_offer_raw(
        purpose="additional", limit=100, available=40, browse_spend=None, quantity=1,
        allow_other_dish=True,
    )}
    ctx = build_turn_context(p.snapshot(state=state))
    resolution = resolve_state(p.proposal(p.pending_answer("accept", "yes")), ctx, "yes")
    result = tr.prepare_read_turn(resolution, ctx)
    assert result.kind == "reject"
    assert result.reason == "legacy_additional_offer_requires_current_capacity"
    # Current whole-cart facts are intentionally absent from the detached read
    # context. A fabricated capacity must never widen the old established path.
    forged = Resolution(decision=ReadPlanDecision(
        reason="read_offer_accepted", browse=BrowseState(query="dosa"), purpose="additional",
        limit=100, available=999, quantity=3, allow_other_dish=True,
    ))
    assert tr.prepare_read_turn(forged, ctx).kind == "reject"


@pytest.mark.parametrize("browse,required", [
    (BrowseState(minutes=20, maximum_minutes=40), "time"),
    (BrowseState(spend=100, money={"maximum": 200, "scope": "total"}), "money"),
    (BrowseState(spend=100, money={"maximum": 200, "scope": "unit"}), "money"),
    (BrowseState(exclude_cheapest=False, excluded_cheapest_price=100), "subject"),
    (BrowseState(spice="spicy", max_spice=2), "subject"),
])
def test_bridge_conflicting_filters_never_widen(browse, required):
    with pytest.raises(tr.UnsupportedLegacyFilter) as exc:
        tr.legacy_browse_task(browse)
    assert exc.value.required_field == required
    ctx = build_turn_context(p.snapshot(state={"browse_context": browse.model_dump(mode="json")}))
    result = tr.prepare_read_turn(canonical_refinement(ctx), ctx)
    assert result.kind in ("clarify", "reject")


def test_regular_same_chat_memory_off_refinement_and_private_history_scope():
    prior = p.browse_raw(cuisine="Desserts", spend=249,
                         money={"maximum": 249, "scope": "total"},
                         provenance={"cuisine": "inherited", "money": "explicit"})
    ctx = build_turn_context(p.snapshot(memory_enabled=False, state={"browse_context": prior}))
    resolution = resolve_state(p.proposal(p.refine_act({
        "money": p.set_patch({"maximum": 160, "maximum_inclusive": False}, "under 160", "money")
    }, quote="under 160")), ctx, "under 160")
    result = tr.prepare_read_turn(resolution, ctx)
    assert result.kind == "read_plan" and result.browse.cuisine == "Desserts"
    assert result.legacy_browse_task()["money"]["maximum"] == 159

    private = build_turn_context(p.snapshot(state={"browse_context": p.browse_raw(
        query="my synthetic usual", restaurant="Synthetic Private Cafe",
        history_mode="usual", provenance={"history_mode": "explicit"},
    )}))
    history = resolve_state(p.proposal({"kind": "read_history", "scope": "usual", "evidence": p.ev("usual", "scope")}), private, "usual")
    assert tr.prepare_read_turn(history, private).kind == "read_plan"
    unrelated = build_turn_context(p.snapshot(actor="u2", cart="u2", scope_key="scope-b"))
    assert tr.prepare_read_turn(history, unrelated).kind == "reject"
    assert tr.prepare_read_turn(Resolution(decision=history.decision), unrelated).kind == "reject"


def test_foreign_ack_decline_and_serialized_detached_resolution_are_not_commands():
    ctx = build_turn_context(p.snapshot())
    foreign = build_turn_context(p.snapshot(actor="u2", cart="u2", scope_key="scope-b"))
    for act, text in ((p.acknowledge("okay"), "okay"), (p.decline(), "no thanks")):
        resolution = resolve_state(p.proposal(act), ctx, text)
        assert tr.prepare_read_turn(resolution, ctx).kind in ("ack", "decline")
        assert tr.prepare_read_turn(resolution, foreign).kind == "reject"
        assert tr.prepare_read_turn(resolution.model_dump(mode="json"), ctx).kind == "reject"


@pytest.mark.parametrize("text,patches,field", [
    ("160 ke neeche", {"money": p.set_patch({"maximum": 160, "maximum_inclusive": False}, "160 ke neeche", "money")}, "money"),
    ("under ₹160", {"money": p.set_patch({"maximum": 500}, "under ₹160", "money")}, "money"),
    ("under ₹160", {"money": p.set_patch({"maximum": 160}, "under ₹160", "money")}, "money"),
    ("under ₹160", {"money": p.set_patch({"maximum": 160, "maximum_inclusive": False, "scope": "unit"}, "under ₹160", "money")}, "money"),
    ("under ₹160", {"quantity": {"kind": "keep"}}, "money"),
    ("under ₹160", {"money": p.set_patch({"minimum": 100, "maximum": 160, "maximum_inclusive": False}, "under ₹160", "money")}, "money"),
    ("show 2 desserts each under ₹160", {"money": p.set_patch({"maximum": 160, "maximum_inclusive": False, "scope": "unit"}, "2", "money"), "quantity": p.set_patch({"value": 2}, "2", "quantity")}, "money"),
    ("within 30 minutes", {"duration": p.set_patch({"maximum_minutes": 90}, "within 30 minutes", "time")}, "time"),
    ("within 30 minutes", {"quantity": {"kind": "keep"}}, "time"),
    ("at least 4.5 stars", {"rating": p.set_patch({"minimum": 3.0}, "at least 4.5 stars", "rating")}, "rating"),
    ("at least 4.5 restaurant rating", {"dish_rating": p.set_patch({"minimum": 4.5}, "at least 4.5 restaurant rating", "rating")}, "rating"),
    ("show 2 desserts", {"quantity": p.set_patch({"value": 9}, "2", "quantity")}, "quantity"),
    ("spice level 0", {"quantity": {"kind": "keep"}}, "subject"),
])
def test_model_misinterpreted_numeric_role_cannot_become_live_read_plan(text, patches, field):
    ctx = build_turn_context(p.snapshot())
    result = resolve_state(p.proposal(p.refine_act(patches, quote=text)), ctx, text)
    if result.decision.kind == "read_plan":
        command = tr.prepare_read_turn(result, ctx)
        assert command.kind in ("clarify", "reject")
        if command.kind == "clarify":
            assert command.required_field == field
    else:
        assert result.decision.kind in ("clarify", "reject")


@pytest.mark.parametrize("text,patches,expected", [
    ("under ₹160", {"money": p.set_patch({"maximum": 160, "maximum_inclusive": False}, "₹160", "money")}, {"money": 159}),
    ("160 se neeche", {"money": p.set_patch({"maximum": 160, "maximum_inclusive": False}, "160 se neeche", "money")}, {"money": 159}),
    ("over ₹180 under ₹250", {"money": p.set_patch({"minimum": 180, "minimum_inclusive": False, "maximum": 250, "maximum_inclusive": False}, "over ₹180 under ₹250", "money")}, {"money": 249}),
    ("show 2 desserts each under ₹160", {"subject": p.set_patch(p.category_subject("Desserts"), "desserts", "subject"), "money": p.set_patch({"maximum": 160, "maximum_inclusive": False, "scope": "unit"}, "each under ₹160", "money"), "quantity": p.set_patch({"value": 2}, "2", "quantity")}, {"money": 159, "quantity": 2}),
    ("within 30 minutes", {"duration": p.set_patch({"maximum_minutes": 30}, "30", "time")}, {"minutes": 30}),
    ("at least 4.5 stars", {"rating": p.set_patch({"minimum": 4.5}, "at least 4.5 stars", "rating")}, {"min_dish_rating": 4.5}),
])
def test_literal_read_plans_preserve_exact_supported_constraints(text, patches, expected):
    ctx = build_turn_context(p.snapshot())
    resolution = resolve_state(p.proposal(p.refine_act(patches, quote=text)), ctx, text)
    command = tr.prepare_read_turn(resolution, ctx)
    assert command.kind == "read_plan", command
    payload = command.legacy_browse_task()
    for field, value in expected.items():
        assert (payload[field]["maximum"] if field == "money" else payload[field]) == value


def test_bare_filter_cannot_change_topic_or_drop_unmentioned_range_bound():
    prior = p.browse_raw(cuisine="Desserts", topic_status="unavailable", spend=250,
                         money={"minimum": 180, "maximum": 250, "scope": "total"})
    ctx = build_turn_context(p.snapshot(state={"browse_context": prior}))
    text = "under ₹230"
    valid_money = p.set_patch({"minimum": 180, "maximum": 230, "maximum_inclusive": False}, text, "money")
    resolution = resolve_state(p.proposal(p.refine_act({"money": valid_money}, quote=text)), ctx, text)
    command = tr.prepare_read_turn(resolution, ctx)
    assert command.kind == "read_plan"
    assert command.browse.cuisine == "Desserts" and command.browse.topic_status == "unavailable"
    assert command.legacy_browse_task()["money"] == {"minimum": 180, "maximum": 229, "scope": "total"}
    wrong_money = p.set_patch({"maximum": 230, "maximum_inclusive": False}, text, "money")
    resolution = resolve_state(p.proposal(p.refine_act({"money": wrong_money}, quote=text)), ctx, text)
    assert tr.prepare_read_turn(resolution, ctx).kind == "clarify"
    wrong_topic = p.set_patch({"kind": "named", "name": "dosa"}, text, "subject")
    resolution = resolve_state(p.proposal(p.refine_act({"money": valid_money, "subject": wrong_topic}, quote=text)), ctx, text)
    assert tr.prepare_read_turn(resolution, ctx).kind == "clarify"



def test_new_filter_only_read_cannot_invent_food_subject():
    ctx = build_turn_context(p.snapshot())
    text = "under ₹160"
    resolution = resolve_state(p.proposal(p.browse_act(
        p.named_subject("biryani"),
        {"money": p.set_patch({"maximum": 160, "maximum_inclusive": False}, text, "money")},
        quote=text,
    )), ctx, text)
    assert tr.prepare_read_turn(resolution, ctx).kind == "clarify"


@pytest.mark.parametrize("text,act", [
    ("show dosa under 160", p.browse_act(p.named_subject("biryani"), {"money": p.set_patch({"maximum": 160, "maximum_inclusive": False}, "under 160", "money")}, quote="show dosa")),
    ("show dosa under 160", p.browse_act(p.broad_subject(), {"money": p.set_patch({"maximum": 160, "maximum_inclusive": False}, "under 160", "money")}, quote="show dosa")),
    ("show dosa from Dosa Cafe 21", p.browse_act(p.named_subject("dosa"), {"venue": p.set_patch({"name": "Imaginary Cafe"}, "Dosa Cafe 21", "subject")}, quote="show dosa")),
    ("show dosa from Dosa Cafe 21", p.browse_act(p.named_subject("dosa"), quote="show dosa")),
    ("show dosa vegetarian", p.browse_act(p.named_subject("dosa"), {"diet": p.set_patch({"diet": "nonveg"}, "vegetarian", "subject")}, quote="show dosa")),
    ("show dosa vegetarian", p.browse_act(p.named_subject("dosa"), quote="show dosa")),
    ("I am allergic to peanuts, show dosa", p.browse_act(p.named_subject("dosa"), quote="show dosa")),
    ("show dosa no peanuts", p.browse_act(p.named_subject("dosa"), quote="show dosa")),
    ("show sweet and dosa", p.browse_act(p.category_subject("Desserts"), quote="show sweet")),
    ("show masala dosa", p.browse_act(p.named_subject("dosa"), quote="show masala dosa")),
    ("show food", {"kind": "read_history", "scope": "usual", "evidence": p.ev("show food", "scope")}),
    ("show my last order", {"kind": "read_history", "scope": "usual", "evidence": p.ev("last order", "scope")}),
    ("show dosa", p.acknowledge("show dosa")),
    ("show cart", p.browse_act(p.broad_subject(), quote="show cart")),
])
def test_model_semantic_read_or_ack_contradicts_literal_never_admitted(text, act):
    ctx = build_turn_context(p.snapshot())
    resolution = resolve_state(p.proposal(act), ctx, text)
    assert tr.prepare_read_turn(resolution, ctx).kind in ("clarify", "reject")


@pytest.mark.parametrize("text,act", [
    ("yes please", p.decline("yes please")),
    ("no thanks", p.pending_answer("accept", "no thanks")),
    ("show dosa", p.pending_answer("accept", "show dosa")),
])
def test_read_offer_polarity_requires_complete_exact_literal(text, act):
    ctx = build_turn_context(p.snapshot(state={"pending": p.read_offer_raw()}))
    resolution = resolve_state(p.proposal(act), ctx, text)
    assert tr.prepare_read_turn(resolution, ctx).kind in ("clarify", "reject")


@pytest.mark.parametrize("text,act", [
    ("show dosa under 160", p.browse_act(p.named_subject("dosa"), {"money": p.set_patch({"maximum": 160, "maximum_inclusive": False}, "under 160", "money")}, quote="show dosa")),
    ("show dosa from Dosa Cafe 21", p.browse_act(p.named_subject("dosa"), {"venue": p.set_patch({"name": "Dosa Cafe 21"}, "Dosa Cafe 21", "subject")}, quote="show dosa")),
    ("show dosa vegetarian", p.browse_act(p.named_subject("dosa"), {"diet": p.set_patch({"diet": "veg"}, "vegetarian", "subject")}, quote="show dosa")),
    ("kuch meetha hai kya 180 ke under", p.browse_act(p.category_subject("Desserts"), {"money": p.set_patch({"maximum": 180, "maximum_inclusive": False}, "180 ke under", "money")}, quote="kuch meetha hai kya")),
    ("show my usual", {"kind": "read_history", "scope": "usual", "evidence": p.ev("my usual", "scope")}),
])
def test_exact_literal_read_subject_venue_diet_history_controls(text, act):
    ctx = build_turn_context(p.snapshot())
    resolution = resolve_state(p.proposal(act), ctx, text)
    assert tr.prepare_read_turn(resolution, ctx).kind == "read_plan"


def test_explicit_generic_new_search_can_clear_old_topic_without_bare_filter_drift():
    ctx = build_turn_context(p.snapshot(state={"browse_context": p.browse_raw(cuisine="Desserts")}))
    text = "show food under ₹200"
    resolution = resolve_state(p.proposal(p.browse_act(
        p.broad_subject(), {"money": p.set_patch({"maximum": 200, "maximum_inclusive": False}, "under ₹200", "money")},
        quote="show food",
    )), ctx, text)
    command = tr.prepare_read_turn(resolution, ctx)
    assert command.kind == "read_plan"
    assert command.browse.cuisine == "" and command.browse.query == ""
    assert command.legacy_browse_task()["money"]["maximum"] == 199


@pytest.mark.parametrize("text,act", [
    ("Don't show my usual", {"kind": "read_history", "scope": "usual", "evidence": p.ev("my usual", "scope")}),
    ("I don't want my usual", {"kind": "read_history", "scope": "usual", "evidence": p.ev("my usual", "scope")}),
    ("Show something other than my usual", {"kind": "read_history", "scope": "usual", "evidence": p.ev("my usual", "scope")}),
    ("Not my usual this time", {"kind": "read_history", "scope": "usual", "evidence": p.ev("my usual", "scope")}),
    ("Don't show my last order", {"kind": "read_history", "scope": "last", "evidence": p.ev("last order", "scope")}),
    ("Don't show dosa", p.browse_act(p.named_subject("dosa"), quote="show dosa")),
    ("do not show dosa", p.browse_act(p.named_subject("dosa"), quote="show dosa")),
    ("dosa nahi chahiye", p.browse_act(p.named_subject("dosa"), quote="dosa")),
])
def test_negated_read_topic_or_history_scope_is_not_positive_authority(text, act):
    ctx = build_turn_context(p.snapshot())
    resolution = resolve_state(p.proposal(act), ctx, text)
    assert tr.prepare_read_turn(resolution, ctx).kind in ("clarify", "reject")


def test_recognized_negative_numeric_or_ranking_filter_and_untried_are_positive_reads():
    ctx = build_turn_context(p.snapshot(state={"browse_context": p.browse_raw(query="dosa")}))
    text = "not under 160"
    resolution = resolve_state(p.proposal(p.refine_act({
        "money": p.set_patch({"minimum": 160}, text, "money"),
    }, quote=text)), ctx, text)
    command = tr.prepare_read_turn(resolution, ctx)
    assert command.kind == "read_plan" and command.legacy_browse_task()["money"]["minimum"] == 160
    text = "not cheapest"
    resolution = resolve_state(p.proposal(p.refine_act({
        "ranking": p.set_patch({"mode": "default", "exclude_cheapest": True}, text, "subject"),
    }, quote=text)), ctx, text)
    command = tr.prepare_read_turn(resolution, ctx)
    assert command.kind == "read_plan" and command.browse.exclude_cheapest
    text = "show something I have not tried"
    resolution = resolve_state(p.proposal({
        "kind": "read_history", "scope": "untried", "evidence": p.ev("have not tried", "scope"),
    }), ctx, text)
    assert tr.prepare_read_turn(resolution, ctx).kind == "read_plan"
