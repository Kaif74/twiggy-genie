"""P2 pure dialogue-state and referent resolver tests (no persistence/writes)."""

from __future__ import annotations

import copy
import socket

import pytest
from pydantic import ValidationError

from genie.state_resolver import Resolution, resolve_state
from genie.turn_context import ClarificationQuestionV3, build_turn_context
from tests.turn_p2_fixtures import (
    acknowledge,
    add_act,
    broad_subject,
    browse_act,
    browse_raw,
    budget_act,
    budget_question_raw,
    card,
    card_candidate,
    category_subject,
    clear_own_act,
    clear_patch,
    decline,
    ev,
    greeting,
    money_value,
    named_subject,
    own_line,
    pending_answer,
    proposal,
    quantity_question_raw,
    read_offer_raw,
    refine_act,
    result_set,
    set_patch,
    set_total_act,
    snapshot,
    target_current,
    target_explicit,
    target_named_dish,
    target_named_line,
    target_ordinal,
    target_single_line,
    target_unresolved,
    two_card_result,
    two_cards,
    utterance_for,
    v3_raw,
)


def resolve(prop, ctx, text=None):
    return resolve_state(
        prop,
        ctx,
        utterance_for(prop) if text is None else text,
    )


def assert_no_execution_surface(value):
    dumped = value.model_dump(mode="json") if hasattr(value, "model_dump") else value
    assert isinstance(dumped, dict)
    for forbidden in (
        "approval_token", "confirmation_id", "budget_approval", "second_confirmation_id",
    ):
        assert forbidden not in str(dumped)


def test_browse_read_scope_with_generic_price_rating_eta_and_quantity_is_typed():
    raw = snapshot()
    before = copy.deepcopy(raw)
    ctx = build_turn_context(raw)
    prop = proposal(
        browse_act(
            named_subject("biryani"),
            patches={
                "money": set_patch(money_value(maximum=100), "under 100", "money"),
                "quantity": set_patch({"value": 2}, "for 2", "quantity"),
                "rating": set_patch({"minimum": 4.5, "subject": "dish"}, "at least 4.5 rating", "rating"),
                "duration": set_patch({"maximum_minutes": 30}, "within 30 minutes", "time"),
                "diet": set_patch({"diet": "veg"}, "veg", "subject"),
                "venue": set_patch({"name": "Dosa Cafe 21"}, "Dosa Cafe 21", "subject"),
            },
            quote="show biryani",
        )
    )

    result = resolve(prop, ctx)

    assert isinstance(result, Resolution)
    assert result.decision.kind == "read_plan"
    assert result.reason == "browse_new"
    assert result.browse_action == "replace"
    assert result.proposed_browse is not None
    browse = result.proposed_browse
    assert browse.query == "biryani"
    assert browse.money.maximum == 100
    assert browse.spend == 100
    assert browse.quantity == 2
    assert browse.min_dish_rating == 4.5
    assert browse.minutes == 30
    assert browse.diet == "veg"
    assert browse.restaurant == "Dosa Cafe 21"
    assert result.decision.browse == browse
    assert result.retire_result_set is True
    assert result.proposed_question is None
    assert result.pending_action == "keep"
    assert raw == before
    with pytest.raises(ValidationError):
        result.decision.kind = "ack"
    assert not hasattr(result, "execute")
    assert not hasattr(result.decision, "execute")


def test_explicit_generic_read_clears_old_topic_and_keeps_only_current_filters():
    ctx = build_turn_context(
        snapshot(
            state={
                "browse_context": browse_raw(
                    cuisine="Desserts",
                    spend=250,
                    money={"minimum": None, "maximum": 250, "scope": "total"},
                    min_dish_rating=4.8,
                    exclude_cheapest=True,
                )
            }
        )
    )
    prop = proposal(
        browse_act(
            broad_subject(),
            patches={
                "money": set_patch(money_value(maximum=1200), "under 1200", "money"),
                "rating": set_patch({"minimum": 4.5, "subject": "restaurant"}, "at least 4.5 rating", "rating"),
                "duration": set_patch({"maximum_minutes": 60}, "within 60 minutes", "time"),
            },
            quote="what food is available",
        )
    )

    result = resolve(prop, ctx)

    assert result.decision.kind == "read_plan"
    assert result.reason == "browse_new"
    browse = result.proposed_browse
    assert browse.query == ""
    assert browse.cuisine == ""
    assert browse.topic_status == "resolved"
    assert browse.money.maximum == 1200
    assert browse.spend == 1200
    assert browse.min_restaurant_rating == 4.5
    assert browse.min_dish_rating is None
    assert browse.minutes == 60
    assert browse.exclude_cheapest is False
    assert browse.min_dish_rating is None


def test_rating_without_subject_defaults_to_dish_rating_like_existing_read_scope():
    ctx = build_turn_context(snapshot())
    prop = proposal(
        browse_act(
            broad_subject(),
            patches={
                "rating": set_patch({"minimum": 4.5}, "at least 4.5 rating", "rating"),
            },
            quote="what food is available",
        )
    )
    result = resolve(prop, ctx)
    assert result.decision.kind == "read_plan"
    assert result.proposed_browse.min_dish_rating == 4.5
    assert result.proposed_browse.min_restaurant_rating is None


def test_prior_no_match_refinement_preserves_unavailable_topic_until_explicit_new_topic():
    ctx = build_turn_context(
        snapshot(
            state={
                "browse_context": browse_raw(
                    query="coffee",
                    topic_status="unavailable",
                    spend=200,
                    money={"minimum": None, "maximum": 200, "scope": "total"},
                    min_dish_rating=4.8,
                    exclude_cheapest=True,
                    provenance={"query": "explicit", "money": "explicit"},
                ),
                "browse_personalization_epoch": 0,
            }
        )
    )
    refine = proposal(
        refine_act(
            {"money": set_patch(money_value(maximum=159), "under 160", "money")},
            quote="under 160",
        )
    )
    refined = resolve(refine, ctx)
    assert refined.decision.kind == "read_plan"
    assert refined.reason == "browse_refine"
    assert refined.proposed_browse.query == "coffee"
    assert refined.proposed_browse.topic_status == "unavailable"
    assert refined.proposed_browse.money.maximum == 159
    assert refined.proposed_browse.spend == 159
    assert refined.proposed_browse.min_dish_rating == 4.8
    assert refined.proposed_browse.exclude_cheapest is True
    assert refined.retire_result_set is True

    new_topic = proposal(
        browse_act(
            category_subject("beverages"),
            patches={"money": set_patch(money_value(maximum=200), "under 200", "money")},
            quote="show cold drinks",
        )
    )
    switched = resolve(new_topic, ctx)
    assert switched.decision.kind == "read_plan"
    assert switched.reason == "browse_new"
    assert switched.proposed_browse.query == ""
    assert switched.proposed_browse.cuisine == "beverages"
    assert switched.proposed_browse.topic_status == "resolved"
    assert switched.proposed_browse.money.maximum == 200
    assert switched.proposed_browse.min_dish_rating is None
    assert switched.proposed_browse.exclude_cheapest is False


def test_correction_patches_only_explicit_slots_and_replaces_subject_explicitly():
    ctx = build_turn_context(
        snapshot(
            state={
                "browse_context": browse_raw(
                    query="biryani",
                    spend=99,
                    money={"minimum": None, "maximum": 99, "scope": "total"},
                    quantity=2,
                    provenance={"query": "explicit", "money": "explicit"},
                )
            }
        )
    )
    prop = proposal(
        refine_act(
            {
                "subject": set_patch(category_subject("Desserts"), "actually desserts", "subject"),
                "money": set_patch(money_value(maximum=200), "under 200", "money"),
            },
            quote="actually show desserts",
        )
    )
    result = resolve(prop, ctx)
    assert result.decision.kind == "read_plan"
    assert result.reason == "browse_refine"
    browse = result.proposed_browse
    assert browse.query == ""
    assert browse.cuisine == "Desserts"
    assert browse.topic_status == "resolved"
    assert browse.money.maximum == 200
    assert browse.quantity == 2

    clear = proposal(
        refine_act(
            {"subject": clear_patch("clear subject", "subject")},
            quote="clear subject",
        )
    )
    cleared = resolve(clear, ctx)
    assert cleared.decision.kind == "read_plan"
    assert cleared.proposed_browse.query == ""
    assert cleared.proposed_browse.cuisine == ""
    assert cleared.proposed_browse.topic_status == "unresolved"
    assert cleared.proposed_browse.money.maximum == 99


def test_hmm_okay_acknowledges_preserves_read_task_and_never_revives_card_authority():
    ctx = build_turn_context(
        snapshot(
            state={
                "browse_context": browse_raw(
                    query="biryani",
                    spend=99,
                    money={"minimum": None, "maximum": 99, "scope": "total"},
                ),
                "result_set": result_set(options=("D0505",), expires=1200.0),
            },
            visible_cards=[card("D0505", "Vada Pav", "Dosa Cafe 21", 92, 20)],
        )
    )
    ack = resolve(proposal(acknowledge("Hmm, okay")), ctx, "Hmm, okay")
    assert ack.decision.kind == "ack"
    assert ack.decision.ack_kind == "acknowledge"
    assert ack.reason == "acknowledged"
    assert ack.browse_action == "keep"
    assert ack.proposed_browse is None
    assert ack.retire_result_set is True
    assert ack.proposed_question is None
    assert ack.pending_action == "keep"

    follow = resolve(
        proposal(
            refine_act(
                {"money": set_patch(money_value(maximum=199), "under 200", "money")},
                quote="under 200",
            )
        ),
        ctx,
    )
    assert follow.decision.kind == "read_plan"
    assert follow.proposed_browse.query == "biryani"
    assert follow.proposed_browse.money.maximum == 199


def test_raise_it_to_200_is_browse_refinement_never_hard_cap_write():
    ctx = build_turn_context(
        snapshot(
            state={
                "browse_context": browse_raw(
                    cuisine="Desserts",
                    spend=99,
                    money={"minimum": None, "maximum": 99, "scope": "total"},
                )
            }
        )
    )
    before = copy.deepcopy(ctx)

    refine = proposal(
        refine_act(
            {"money": set_patch(money_value(maximum=200), "Raise it to ₹200", "money")},
            quote="Raise it to ₹200",
        )
    )
    refined = resolve(refine, ctx, "Raise it to ₹200")
    assert refined.decision.kind == "read_plan"
    assert refined.reason == "browse_refine"
    assert refined.proposed_browse.cuisine == "Desserts"
    assert refined.proposed_browse.money.maximum == 200
    assert refined.decision.kind != "would_mutate"

    hard_cap = proposal(
        budget_act(
            scope="order_hard_cap",
            change="set",
            amount=200,
            quote="Raise it to ₹200",
        )
    )
    hard_cap = proposal(
        {
            **hard_cap.acts[0].model_dump(mode="json"),
            "amount_evidence": ev("₹200", "money"),
        }
    )
    ambiguous = resolve(hard_cap, ctx, "Raise it to ₹200")
    assert ambiguous.decision.kind == "clarify"
    # Explicit order cap establishes the scope; the ambiguous utterance does not.
    explicit_text = "Raise this order limit to ₹200"
    explicit_cap = proposal({
        **hard_cap.acts[0].model_dump(mode="json"),
        "action_evidence": ev(explicit_text, "action"),
    })
    cap_result = resolve(explicit_cap, ctx, explicit_text)
    assert cap_result.decision.kind == "would_mutate"
    assert cap_result.decision.operation == "budget_change"
    assert cap_result.decision.status == "hypothetical"
    assert cap_result.decision.budget_scope == "order_hard_cap"
    assert cap_result.decision.budget_change == "set"
    assert cap_result.decision.budget_amount == 200
    assert "current_revision" in cap_result.decision.preconditions
    assert "role_authority" in cap_result.decision.preconditions
    assert cap_result.decision.blocked_reason is None
    assert cap_result.proposed_question is None
    assert cap_result.pending_action == "keep"
    assert ctx == before
    assert_no_execution_surface(cap_result.decision)

    browse_filter = proposal(
        {
            **budget_act(
                scope="browse_filter",
                change="set",
                amount=200,
                quote="Raise it to ₹200",
            ),
            "amount_evidence": ev("₹200", "money"),
        }
    )
    ambiguous_filter = resolve(browse_filter, ctx, "Raise it to ₹200")
    assert ambiguous_filter.decision.kind == "clarify"
    explicit_filter = "Raise search budget to ₹200"
    browse_filter = proposal({
        **browse_filter.acts[0].model_dump(mode="json"),
        "action_evidence": ev(explicit_filter, "action"),
    })
    filter_result = resolve(browse_filter, ctx, explicit_filter)
    assert filter_result.decision.kind == "read_plan"
    assert filter_result.proposed_browse.money.maximum == 200
    assert filter_result.decision.kind != "would_mutate"


def test_yes_after_read_offer_is_read_only_and_expired_or_stale_offer_cannot_redeem():
    state = {
        "pending": read_offer_raw(query="dosa", browse_spend=249, limit=250),
        "browse_context": browse_raw(
            query="dosa",
            spend=249,
            money={"minimum": None, "maximum": 249, "scope": "total"},
        ),
    }
    raw = snapshot(state=state)
    before = copy.deepcopy(raw)
    ctx = build_turn_context(raw)
    assert ctx.pending is not None and ctx.pending.version == 2
    assert ctx.minimal_context().pending is None

    accepted = resolve(
        proposal(pending_answer("accept", quote="yes")),
        ctx,
        "yes",
    )
    assert accepted.decision.kind == "read_plan"
    assert accepted.reason == "read_offer_accepted"
    assert accepted.decision.browse.query == "dosa"
    assert accepted.decision.purpose == "browse"
    assert accepted.decision.limit == 250
    assert accepted.decision.quantity == 1
    assert accepted.pending_action == "consume"
    assert accepted.retire_result_set is True
    assert accepted.proposed_question is None
    assert raw == before
    assert_no_execution_surface(accepted.decision)

    declined = resolve(
        proposal(pending_answer("decline", quote="no thanks")),
        ctx,
        "no thanks",
    )
    assert declined.decision.kind == "ack"
    assert declined.decision.ack_kind == "decline"
    assert declined.reason == "pending_declined"
    assert declined.pending_action in {"clear", "consume"}
    assert declined.browse_action == "clear"
    assert declined.retire_result_set is True

    expired = build_turn_context(
        snapshot(state={"pending": read_offer_raw(expires_at=999.0)})
    )
    assert expired.pending is None and expired.pending_issue == "expired"
    expired_reply = resolve(
        proposal(pending_answer("accept", quote="yes")),
        expired,
        "yes",
    )
    assert expired_reply.decision.kind == "clarify"
    assert expired_reply.reason == "stale_pending_expired"
    assert expired_reply.pending_action == "clear"
    assert expired_reply.proposed_question is None

    stale_revision = build_turn_context(
        snapshot(state={"pending": read_offer_raw(revision=1)})
    )
    assert stale_revision.pending_issue == "stale_cart_revision"
    stale_reply = resolve(
        proposal(pending_answer("accept", quote="yes")),
        stale_revision,
        "yes",
    )
    assert stale_reply.decision.kind == "clarify"
    assert stale_reply.reason == "stale_pending_cart_revision"

    foreign = build_turn_context(
        snapshot(state={"pending": read_offer_raw(actor="other")})
    )
    assert foreign.pending_issue == "stale_scope"
    foreign_reply = resolve(
        proposal(pending_answer("accept", quote="yes")),
        foreign,
        "yes",
    )
    assert foreign_reply.decision.kind == "clarify"
    assert foreign_reply.reason == "stale_pending_scope"


def test_same_account_cross_tab_account_group_reset_and_stale_epoch_are_never_revived():
    v3_pending = v3_raw(
        kind="which_card",
        candidates=[
            card_candidate("O1", "D0505", "Vada Pav", "Dosa Cafe 21", 92, 20),
            card_candidate("O2", "D0522", "Masala Dosa", "Dosa Cafe 21", 140, 25),
        ],
        origin_result=two_card_result(),
    )
    cross_tab = build_turn_context(
        snapshot(
            scope_key="scope-b",
            state={"pending": v3_pending},
            visible_cards=two_cards(),
        )
    )
    assert cross_tab.pending is None
    assert cross_tab.pending_issue == "stale_scope"
    cross_tab_reply = resolve(
        proposal(pending_answer("accept", quote="yes")),
        cross_tab,
        "yes",
    )
    assert cross_tab_reply.decision.kind == "clarify"
    assert cross_tab_reply.reason == "stale_pending_scope"

    fresh_tab = build_turn_context(snapshot(scope_key="scope-b"))
    blank = resolve(
        proposal(add_act(target_current("add it"), quote="add it")),
        fresh_tab,
        "add it",
    )
    assert blank.decision.kind == "clarify"
    assert blank.reason == "no_current_result"
    assert blank.decision.required_field == "card"

    group_switch = build_turn_context(
        snapshot(
            cart="group-1",
            cart_revision=3,
            state={"result_set": result_set(cart_revision=2)},
            visible_cards=two_cards(),
        )
    )
    assert group_switch.result_issue == "stale_cart_revision"
    group_reply = resolve(
        proposal(add_act(target_current("add it"), quote="add it")),
        group_switch,
        "add it",
    )
    assert group_reply.decision.kind == "clarify"
    assert group_reply.reason == "stale_result_cart_revision"
    assert group_reply.retire_result_set is True

    account_switch = build_turn_context(
        snapshot(
            actor="u2",
            cart="u2",
            state={"pending": read_offer_raw(actor="u1", cart="u1")},
        )
    )
    assert account_switch.pending_issue == "stale_scope"
    account_reply = resolve(
        proposal(pending_answer("accept", quote="yes")),
        account_switch,
        "yes",
    )
    assert account_reply.decision.kind == "clarify"
    assert account_reply.reason == "stale_pending_scope"

    reset_ctx = build_turn_context(snapshot(state={}))
    reset_reply = resolve(
        proposal(add_act(target_current("add it"), quote="add it")),
        reset_ctx,
        "add it",
    )
    assert reset_reply.decision.kind == "clarify"
    assert reset_reply.reason == "no_current_result"

    stale_generation = build_turn_context(
        snapshot(
            generation=2,
            state={"result_set": result_set(generation=1)},
            visible_cards=two_cards(),
        )
    )
    assert stale_generation.result_issue == "stale_generation"
    gen_reply = resolve(
        proposal(add_act(target_current("add it"), quote="add it")),
        stale_generation,
        "add it",
    )
    assert gen_reply.reason == "stale_result_generation"

    stale_epoch = build_turn_context(
        snapshot(
            memory_epoch=2,
            state={"result_set": result_set(personalization_epoch=1)},
            visible_cards=two_cards(),
        )
    )
    assert stale_epoch.result_issue == "stale_epoch"
    epoch_reply = resolve(
        proposal(add_act(target_current("add it"), quote="add it")),
        stale_epoch,
        "add it",
    )
    assert epoch_reply.reason == "stale_result_epoch"

    disabled = build_turn_context(
        snapshot(
            memory_enabled=False,
            state={"result_set": result_set(personalization_epoch=0)},
            visible_cards=two_cards(),
        )
    )
    assert disabled.result_issue == "disabled_memory"
    disabled_reply = resolve(
        proposal(add_act(target_current("add it"), quote="add it")),
        disabled,
        "add it",
    )
    assert disabled_reply.reason == "stale_result_memory_disabled"

    stale_pending_epoch = build_turn_context(
        snapshot(
            memory_epoch=3,
            state={
                "pending": v3_raw(
                    kind="which_card",
                    history_epoch=0,
                    candidates=[
                        card_candidate("O1", "D0505", "Vada Pav", "Dosa Cafe 21", 92, 20),
                        card_candidate("O2", "D0522", "Masala Dosa", "Dosa Cafe 21", 140, 25),
                    ],
                    origin_result=two_card_result(),
                )
            },
            visible_cards=two_cards(),
        )
    )
    assert stale_pending_epoch.pending_issue == "stale_epoch"
    pending_epoch_reply = resolve(
        proposal(pending_answer("accept", quote="yes")),
        stale_pending_epoch,
        "yes",
    )
    assert pending_epoch_reply.reason == "stale_pending_epoch"

    disabled_browse = build_turn_context(
        snapshot(
            memory_enabled=False,
            state={
                "browse_context": browse_raw(cuisine="Desserts"),
                "browse_personalization_epoch": 0,
            },
        )
    )
    assert disabled_browse.browse_issue == "disabled_memory"
    fresh = resolve(
        proposal(
            browse_act(
                category_subject("Desserts"),
                quote="show desserts",
            )
        ),
        disabled_browse,
    )
    assert fresh.decision.kind == "read_plan"
    assert fresh.proposed_browse.cuisine == "Desserts"


def test_multiple_cards_never_blindly_pick_first_and_propose_v3_which_card():
    raw = snapshot(
        state={"result_set": two_card_result()},
        visible_cards=two_cards(),
    )
    before = copy.deepcopy(raw)
    ctx = build_turn_context(raw)
    prop = proposal(add_act(target_current("add it"), quote="add it"))

    result = resolve(prop, ctx, "add it")

    assert result.decision.kind == "clarify"
    assert result.reason == "ambiguous_multiple_cards"
    assert result.decision.required_field == "card"
    assert result.pending_action == "propose"
    assert result.retire_result_set is True
    question = result.proposed_question
    assert isinstance(question, ClarificationQuestionV3)
    assert question.version == 3
    assert question.kind == "which_card"
    assert question.requested_field == "card"
    assert question.original_intent == "add"
    assert question.actor == "u1"
    assert question.cart == "u1"
    assert question.view_scope_hash == "scope-a"
    assert question.generation == 1
    assert question.issue_turn_revision == 5
    assert question.expected_cart_revision == 2
    assert question.attempts == 0
    assert 0 < question.expires_at - question.created_at <= 300
    assert [c.alias for c in question.candidates] == ["O1", "O2"]
    assert [c.private_id for c in question.candidates] == ["D0505", "D0522"]
    assert question.origin_result.id == "rs-1"
    assert raw == before
    dumped = question.model_dump_json()
    assert "add it" not in dumped
    assert_no_execution_surface(question)
    with pytest.raises(ValidationError):
        ClarificationQuestionV3.model_validate(
            {**question.model_dump(mode="json"), "approval_token": "forged"}
        )
    schema_text = str(ClarificationQuestionV3.model_json_schema())
    assert "approval_token" not in schema_text

    follow_raw = snapshot(
        state={"pending": question.model_dump(mode="json")},
        visible_cards=two_cards(),
    )
    follow_ctx = build_turn_context(follow_raw)
    assert follow_ctx.pending is not None
    follow = resolve(
        proposal(
            add_act(
                target_ordinal(2, quote="the second one"),
                quote="add the second one",
            )
        ),
        follow_ctx,
        "add the second one",
    )
    assert follow.decision.kind == "would_mutate"
    assert follow.decision.operation == "add"
    assert follow.decision.status == "hypothetical"
    assert follow.decision.target_dish_id == "D0522"
    assert follow.decision.target_dish_id != "D0505"
    assert follow.decision.preconditions
    assert follow.pending_action == "consume"
    assert follow.proposed_question is None
    assert follow.reason == "action_ready"


def test_multiple_exact_variants_ask_focused_question_then_resolve_exact_variant():
    variants = [
        card("D0505", "Dosa", "Dosa Cafe 21", 92, 20, variant="Plain"),
        card("D0522", "Dosa", "Dosa Cafe 21", 140, 25, variant="Masala"),
    ]
    raw = snapshot(
        state={"result_set": two_card_result()},
        visible_cards=variants,
    )
    ctx = build_turn_context(raw)
    ambiguous = resolve(
        proposal(
            add_act(
                target_named_dish("Dosa", quote="add dosa"),
                quote="add dosa",
            )
        ),
        ctx,
        "add dosa",
    )
    assert ambiguous.decision.kind == "clarify"
    assert ambiguous.reason == "ambiguous_multiple_cards"
    assert ambiguous.pending_action == "propose"
    question = ambiguous.proposed_question
    assert question is not None and question.kind == "which_card"
    assert len(question.candidates) == 2
    assert {c.variant for c in question.candidates} == {"Plain", "Masala"}

    follow_ctx = build_turn_context(
        snapshot(
            state={"pending": question.model_dump(mode="json")},
            visible_cards=variants,
        )
    )
    still_ambiguous = resolve(
        proposal(
            add_act(
                target_named_dish(
                    "Dosa",
                    venue="Dosa Cafe 21",
                    quote="add dosa from Dosa Cafe 21",
                ),
                quote="add dosa from Dosa Cafe 21",
            )
        ),
        follow_ctx,
        "add dosa from Dosa Cafe 21",
    )
    assert still_ambiguous.decision.kind == "clarify"
    assert still_ambiguous.reason == "ambiguous_multiple_cards"
    assert still_ambiguous.decision.required_field == "card"
    assert still_ambiguous.pending_action == "propose"
    updated = still_ambiguous.proposed_question
    assert updated is not None
    assert updated.kind == "which_card"
    assert updated.question_id == question.question_id
    assert updated.created_at == question.created_at
    assert updated.expires_at == question.expires_at
    assert updated.attempts == 1

    exact_ctx = build_turn_context(
        snapshot(
            state={"pending": updated.model_dump(mode="json")},
            visible_cards=variants,
        )
    )
    exact = resolve(
        proposal(
            add_act(
                target_named_dish(
                    "Dosa",
                    venue="Dosa Cafe 21",
                    variant="Masala",
                    quote="add masala dosa",
                ),
                quote="add masala dosa",
            )
        ),
        exact_ctx,
        "add masala dosa",
    )
    assert exact.decision.kind == "would_mutate"
    assert exact.decision.operation == "add"
    assert exact.decision.target_dish_id == "D0522"
    assert exact.pending_action == "consume"


def test_out_of_range_and_wrong_pending_answers_increment_attempts_and_expire_at_three():
    raw = snapshot(
        state={"result_set": two_card_result()},
        visible_cards=two_cards(),
    )
    ctx = build_turn_context(raw)
    initial = resolve(
        proposal(add_act(target_current("add it"), quote="add it")),
        ctx,
        "add it",
    )
    question = initial.proposed_question
    assert question is not None
    pending_dump = question.model_dump(mode="json")

    for expected_attempts in (1, 2):
        pending_ctx = build_turn_context(
            snapshot(state={"pending": pending_dump}, visible_cards=two_cards())
        )
        reply = resolve(
            proposal(
                add_act(
                    target_ordinal(3, quote="third one"),
                    quote="add the third one",
                )
            ),
            pending_ctx,
            "add the third one",
        )
        assert reply.decision.kind == "clarify"
        assert reply.decision.required_field == "card"
        assert reply.pending_action == "propose"
        assert reply.proposed_question is not None
        assert reply.proposed_question.attempts == expected_attempts
        assert reply.proposed_question.question_id == question.question_id
        assert reply.proposed_question.created_at == question.created_at
        assert reply.proposed_question.expires_at == question.expires_at
        pending_dump = reply.proposed_question.model_dump(mode="json")

    exhausted_ctx = build_turn_context(
        snapshot(state={"pending": pending_dump}, visible_cards=two_cards())
    )
    exhausted = resolve(
        proposal(
            add_act(
                target_ordinal(3, quote="third one"),
                quote="add the third one",
            )
        ),
        exhausted_ctx,
        "add the third one",
    )
    assert exhausted.decision.kind == "clarify"
    assert exhausted.reason == "pending_attempts_exhausted"
    assert exhausted.pending_action == "clear"
    assert exhausted.proposed_question is None
    assert exhausted.retire_result_set is True


def test_unique_own_line_resolves_exact_line_but_multiple_lines_clarify_and_never_guess():
    one = build_turn_context(
        snapshot(own_lines=[own_line("line-1", "D0505", "Vada Pav", 1, 92)])
    )
    single = resolve(
        proposal(
            set_total_act(
                target_single_line("L1", quote="make it 2"),
                count=2,
                quote="make it 2",
            )
        ),
        one,
        "make it 2",
    )
    assert single.decision.kind == "would_mutate"
    assert single.decision.operation == "set_total"
    assert single.decision.status == "hypothetical"
    assert single.decision.target_line_id == "line-1"
    assert single.decision.target_dish_id == "D0505"
    assert single.decision.quantity == 2
    assert "actor_ownership" in single.decision.preconditions
    assert "current_revision" in single.decision.preconditions
    assert single.pending_action == "keep"

    lines = [
        own_line("line-1", "D0505", "Vada Pav", 1, 92),
        own_line("line-2", "D0522", "Vada Pav", 1, 140),
    ]
    two = build_turn_context(snapshot(own_lines=lines))
    ambiguous = resolve(
        proposal(
            set_total_act(
                target_named_line("Vada Pav", quote="vada pav"),
                count=3,
                quote="make vada pav 3",
            )
        ),
        two,
        "make vada pav 3",
    )
    assert ambiguous.decision.kind == "clarify"
    assert ambiguous.reason == "ambiguous_multiple_lines"
    assert ambiguous.decision.required_field == "line"
    assert ambiguous.pending_action == "propose"
    question = ambiguous.proposed_question
    assert question is not None
    assert question.kind == "which_owned_line"
    assert question.requested_field == "line"
    assert question.original_intent == "set_total"
    assert question.fields.quantity == 3
    assert [c.alias for c in question.candidates] == ["L1", "L2"]
    assert [c.private_id for c in question.candidates] == ["line-1", "line-2"]

    follow_ctx = build_turn_context(
        snapshot(
            state={"pending": question.model_dump(mode="json")},
            own_lines=lines,
        )
    )
    chosen = resolve(
        proposal(
            set_total_act(
                target_single_line("L2", quote="L2"),
                count=3,
                quote="make it 3",
            )
        ),
        follow_ctx,
        "L2 make it 3",
    )
    assert chosen.decision.kind == "would_mutate"
    assert chosen.decision.operation == "set_total"
    assert chosen.decision.target_line_id == "line-2"
    assert chosen.decision.target_dish_id == "D0522"
    assert chosen.decision.quantity == 3
    assert chosen.pending_action == "consume"

    out_of_range = resolve(
        proposal(
            set_total_act(
                target_single_line("L3", quote="L3"),
                count=2,
                quote="make L3 2",
            )
        ),
        two,
        "L3 make L3 2",
    )
    assert out_of_range.decision.kind == "clarify"
    assert out_of_range.reason == "target_out_of_range"
    assert out_of_range.decision.required_field == "line"


def test_fresh_explicit_code_is_separate_from_stale_card_authority_and_retired_list():
    raw = snapshot(
        state={
            "retired_dish_ids": ["D0999"],
            "result_set": result_set(options=("D0505",), expires=999.0),
        },
        visible_cards=[card("D0505")],
    )
    ctx = build_turn_context(raw)
    assert ctx.result_set is None
    assert ctx.result_issue == "expired"
    stale = resolve(
        proposal(add_act(target_current("add it"), quote="add it")),
        ctx,
        "add it",
    )
    assert stale.decision.kind == "clarify"
    assert stale.reason == "stale_result_expired"
    assert stale.decision.required_field == "card"
    assert stale.proposed_question is None

    explicit = resolve(
        proposal(add_act(target_explicit("D0999", quote="add D0999"), quote="add D0999")),
        ctx,
        "add D0999",
    )
    assert explicit.decision.kind == "would_mutate"
    assert explicit.decision.operation == "add"
    assert explicit.decision.target_dish_id == "D0999"
    assert explicit.decision.status == "hypothetical"
    assert "fresh_explicit_code" in explicit.decision.preconditions
    assert "literal_evidence" in explicit.decision.preconditions

    unresolved = resolve(
        proposal(add_act(target_unresolved("it"), quote="add it")),
        ctx,
        "add it",
    )
    assert unresolved.decision.kind == "clarify"
    assert unresolved.reason == "missing_target"


def test_budget_missing_scope_then_amount_merges_partials_and_never_persists():
    raw = snapshot(
        state={
            "browse_context": browse_raw(cuisine="Desserts"),
            "browse_personalization_epoch": 0,
        }
    )
    before = copy.deepcopy(raw)
    ctx = build_turn_context(raw)
    first = resolve(
        proposal(
            budget_act(
                scope="unspecified",
                change="set",
                amount=1000,
                quote="change my budget limit to 1000",
            )
        ),
        ctx,
        "change my budget limit to 1000",
    )
    assert first.decision.kind == "clarify"
    assert first.reason == "budget_scope_missing"
    assert first.decision.required_field == "budget_scope"
    assert first.pending_action == "propose"
    question = first.proposed_question
    assert question is not None
    assert question.kind == "which_budget_scope"
    assert question.requested_field == "budget_scope"
    assert question.original_intent == "budget_change"
    assert question.fields.budget_amount == 1000
    assert question.fields.budget_change == "set"
    assert question.fields.budget_scope is None
    assert question.candidates == ()
    assert question.attempts == 0
    assert 0 < question.expires_at - question.created_at <= 300
    assert question.issue_turn_revision == 5
    assert question.expected_cart_revision == 2
    evidence_fields = {item.field for item in question.field_evidence}
    assert {"action", "budget_amount"} <= evidence_fields
    assert all(item.action_evidence_valid for item in question.field_evidence)
    assert all(item.request_digest == "req-digest-1" for item in question.field_evidence)
    dumped = question.model_dump_json()
    assert "change my budget limit" not in dumped
    assert "1000 please" not in dumped
    assert_no_execution_surface(question)
    assert raw == before

    pending_raw = snapshot(
        state={
            "pending": question.model_dump(mode="json"),
            "browse_context": browse_raw(cuisine="Desserts"),
        }
    )
    pending_ctx = build_turn_context(pending_raw)
    second = resolve(
        proposal(
            budget_act(
                scope="order_hard_cap",
                change="set",
                amount=None,
                quote="for this order",
            )
        ),
        pending_ctx,
        "for this order",
    )
    assert second.decision.kind == "would_mutate"
    assert second.decision.operation == "budget_change"
    assert second.decision.status == "hypothetical"
    assert second.decision.budget_scope == "order_hard_cap"
    assert second.decision.budget_change == "set"
    assert second.decision.budget_amount == 1000
    assert "role_authority" in second.decision.preconditions
    assert "current_revision" in second.decision.preconditions
    assert second.pending_action == "consume"
    assert second.proposed_question is None
    assert second.reason == "action_ready"

    missing_amount = resolve(
        proposal(
            budget_act(
                scope="order_hard_cap",
                change="set",
                amount=None,
                quote="change my budget limit for this order",
            )
        ),
        ctx,
        "change my budget limit for this order",
    )
    assert missing_amount.decision.kind == "clarify"
    assert missing_amount.reason == "budget_amount_missing"
    assert missing_amount.decision.required_field == "budget_amount"
    amount_question = missing_amount.proposed_question
    assert amount_question is not None
    assert amount_question.kind == "which_budget_amount"
    assert amount_question.requested_field == "budget_amount"
    assert amount_question.fields.budget_scope == "order_hard_cap"
    assert amount_question.fields.budget_change == "set"
    assert amount_question.fields.budget_amount is None

    amount_ctx = build_turn_context(
        snapshot(state={"pending": amount_question.model_dump(mode="json")})
    )
    answered = resolve(
        proposal(
            budget_act(
                scope="order_hard_cap",
                change="set",
                amount=1000,
                quote="1000",
            )
        ),
        amount_ctx,
        "1000",
    )
    assert answered.decision.kind == "would_mutate"
    assert answered.decision.operation == "budget_change"
    assert answered.decision.budget_scope == "order_hard_cap"
    assert answered.decision.budget_amount == 1000
    assert answered.pending_action == "consume"


def test_wrong_budget_answer_keeps_partials_reasks_exact_field_and_closes_after_three():
    ctx = build_turn_context(snapshot())
    missing_amount = resolve(
        proposal(
            budget_act(
                scope="order_hard_cap",
                change="set",
                amount=None,
                quote="change my budget limit for this order",
            )
        ),
        ctx,
        "change my budget limit for this order",
    )
    question = missing_amount.proposed_question
    assert question is not None and question.kind == "which_budget_amount"
    pending_dump = question.model_dump(mode="json")

    for expected_attempts in (1, 2):
        pending_ctx = build_turn_context(snapshot(state={"pending": pending_dump}))
        wrong = resolve(
            proposal(pending_answer("accept", quote="yes")),
            pending_ctx,
            "yes",
        )
        assert wrong.decision.kind == "clarify"
        assert wrong.reason == "pending_answer_wrong_field"
        assert wrong.decision.required_field == "budget_amount"
        assert wrong.pending_action == "propose"
        assert wrong.proposed_question is not None
        assert wrong.proposed_question.kind == "which_budget_amount"
        assert wrong.proposed_question.fields.budget_scope == "order_hard_cap"
        assert wrong.proposed_question.fields.budget_change == "set"
        assert wrong.proposed_question.fields.budget_amount is None
        assert wrong.proposed_question.attempts == expected_attempts
        assert wrong.proposed_question.question_id == question.question_id
        assert wrong.proposed_question.created_at == question.created_at
        assert wrong.proposed_question.expires_at == question.expires_at
        pending_dump = wrong.proposed_question.model_dump(mode="json")

    final_ctx = build_turn_context(snapshot(state={"pending": pending_dump}))
    exhausted = resolve(
        proposal(pending_answer("accept", quote="yes")),
        final_ctx,
        "yes",
    )
    assert exhausted.decision.kind == "clarify"
    assert exhausted.reason == "pending_attempts_exhausted"
    assert exhausted.pending_action == "clear"
    assert exhausted.proposed_question is None

    decline_ctx = build_turn_context(
        snapshot(state={"pending": question.model_dump(mode="json")})
    )
    declined = resolve(
        proposal(pending_answer("decline", quote="no thanks")),
        decline_ctx,
        "no thanks",
    )
    assert declined.decision.kind == "ack"
    assert declined.decision.ack_kind == "decline"
    assert declined.reason == "pending_declined"
    assert declined.pending_action in {"clear", "consume"}


def test_clear_own_only_proposes_nonfinancial_confirmation_and_stays_inert():
    lines = [
        own_line("line-1", "D0505", "Vada Pav", 1, 92),
        own_line("line-2", "D0522", "Masala Dosa", 1, 140),
    ]
    ctx = build_turn_context(snapshot(own_lines=lines))
    asked = resolve(
        proposal(clear_own_act(quote="clear my cart")),
        ctx,
        "clear my cart",
    )
    assert asked.decision.kind == "clarify"
    assert asked.reason == "clear_own_confirmation_required"
    assert asked.decision.required_field == "confirmation"
    assert asked.pending_action == "propose"
    question = asked.proposed_question
    assert question is not None
    assert question.kind == "confirm_clear_own"
    assert question.requested_field == "confirmation"
    assert question.original_intent == "clear_own"
    assert [c.alias for c in question.candidates] == ["L1", "L2"]
    assert_no_execution_surface(question)

    confirm_ctx = build_turn_context(
        snapshot(state={"pending": question.model_dump(mode="json")}, own_lines=lines)
    )
    accepted = resolve(
        proposal(pending_answer("accept", quote="yes")),
        confirm_ctx,
        "yes",
    )
    assert accepted.decision.kind == "would_mutate"
    assert accepted.decision.operation == "clear_own"
    assert accepted.decision.status == "blocked"
    assert accepted.decision.blocked_reason == "clear_own_not_enabled"
    assert "atomic_receipt" in accepted.decision.preconditions
    assert accepted.pending_action == "consume"
    assert accepted.decision.target_line_id is None

    empty = resolve(
        proposal(clear_own_act(quote="clear my cart")),
        build_turn_context(snapshot()),
        "clear my cart",
    )
    assert empty.decision.kind == "clarify"
    assert empty.reason == "no_current_lines"


def test_v2_financial_pending_is_preserved_and_p2_never_authorizes_or_leaks_it():
    ctx = build_turn_context(
        snapshot(state={"pending": budget_question_raw()})
    )
    assert ctx.pending is not None and ctx.pending.version == 2
    assert ctx.minimal_context().pending is None
    result = resolve(
        proposal(pending_answer("accept", quote="yes")),
        ctx,
        "yes",
    )
    assert result.decision.kind == "would_mutate"
    assert result.decision.operation == "legacy_pending_answer"
    assert result.decision.status == "blocked"
    assert result.decision.blocked_reason == "legacy_capability_authority_required"
    assert result.decision.target_dish_id is None
    assert result.decision.target_line_id is None
    assert result.pending_action == "keep"
    assert result.proposed_question is None
    assert_no_execution_surface(result.decision)

    quantity_ctx = build_turn_context(
        snapshot(
            state={"pending": quantity_question_raw()},
            own_lines=[own_line("l1", "D0505", "Vada Pav"), own_line("l2", "D0522", "Dosa")],
        )
    )
    quantity_reply = resolve(
        proposal(pending_answer("accept", quote="yes")),
        quantity_ctx,
        "yes",
    )
    assert quantity_reply.decision.kind == "clarify"
    assert quantity_reply.decision.required_field == "line"
    assert quantity_reply.pending_action == "keep"


def test_negation_and_decline_close_exact_pending_without_any_mutation_or_revival():
    raw = snapshot(
        state={
            "browse_context": browse_raw(
                query="biryani",
                spend=99,
                money={"minimum": None, "maximum": 99, "scope": "total"},
            ),
            "result_set": two_card_result(),
            "focus": {
                "kind": "read",
                "result_set_id": "rs-1",
                "scope_key": "scope-a",
                "generation": 1,
                "cart_revision": 2,
                "issued_revision": 5,
                "expires_at": 1200.0,
                "personalization_epoch": None,
            },
        },
        visible_cards=two_cards(),
    )
    before = copy.deepcopy(raw)
    ctx = build_turn_context(raw)
    declined = resolve(proposal(decline("no thanks")), ctx, "no thanks")
    assert declined.decision.kind == "ack"
    assert declined.decision.ack_kind == "decline"
    assert declined.reason == "declined"
    assert declined.pending_action == "clear"
    assert declined.browse_action == "clear"
    assert declined.retire_result_set is True
    assert declined.clear_focus is True
    assert declined.proposed_question is None
    assert declined.proposed_browse is None
    assert raw == before
    assert_no_execution_surface(declined.decision)


def test_acknowledgement_while_sensitive_financial_pending_retires_only_that_question():
    ctx = build_turn_context(
        snapshot(
            state={
                "pending": budget_question_raw(),
                "browse_context": browse_raw(cuisine="Desserts"),
            }
        )
    )
    ack = resolve(proposal(acknowledge("Hmm, okay")), ctx, "Hmm, okay")
    assert ack.decision.kind == "ack"
    assert ack.pending_action == "clear"
    assert ack.retire_result_set is True
    assert ack.proposed_question is None
    assert ack.browse_action == "keep"


def test_evidence_and_input_failures_are_stable_rejects_and_never_mutate():
    ctx = build_turn_context(snapshot())
    good = proposal(acknowledge("Hmm, okay"))

    ungrounded = resolve_state(good, ctx, "something else entirely")
    assert ungrounded.decision.kind == "reject"
    assert ungrounded.reason == "evidence_not_grounded"

    bad_proposal = resolve_state({"schema_version": 1}, ctx, "Hmm, okay")
    assert bad_proposal.decision.kind == "reject"
    assert bad_proposal.reason == "invalid_proposal"

    bad_context = resolve_state(good, {"actor": "u1"}, "Hmm, okay")
    assert bad_context.decision.kind == "reject"
    assert bad_context.reason == "invalid_context"

    for bad_text in (None, "", "x" * 801, 17):
        bad_evidence = resolve_state(good, ctx, bad_text)
        assert bad_evidence.decision.kind == "reject"
        assert bad_evidence.reason == "invalid_evidence"

    safety = proposal(
        {
            "kind": "safety_declaration",
            "subject": "ingredient",
            "value": "peanut",
            "stance": "avoid",
            "evidence": ev("no peanuts"),
        }
    )
    policy = resolve(safety, ctx, "no peanuts")
    assert policy.decision.kind == "reject"
    assert policy.reason == "policy_owned_action"

    compound = proposal(greeting("hi"), acknowledge("thanks"))
    combined = resolve(compound, ctx, "hi thanks")
    assert combined.decision.kind == "reject"
    assert combined.reason == "unsupported_compound"


def test_pure_plan_has_no_execution_surface_and_persisted_snapshot_stays_untouched(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    raw = snapshot(
        state={
            "browse_context": browse_raw(
                cuisine="Desserts",
                spend=99,
                money={"minimum": None, "maximum": 99, "scope": "total"},
            ),
            "browse_personalization_epoch": 0,
            "retired_dish_ids": ["D0999"],
        }
    )
    before = copy.deepcopy(raw)
    ctx = build_turn_context(raw)
    result = resolve(
        proposal(
            browse_act(
                broad_subject(),
                patches={
                    "money": set_patch(money_value(maximum=1200), "under 1200", "money"),
                },
                quote="show food under 1200",
            )
        ),
        ctx,
        "show food under 1200",
    )
    assert raw == before
    assert result.decision.kind == "read_plan"
    with pytest.raises(ValidationError):
        result.decision.kind = "reject"
    for attr in (
        "execute", "apply", "persist", "save", "write", "commit", "dispatch", "tool",
    ):
        assert not hasattr(result, attr)
        assert not hasattr(result.decision, attr)
        assert not hasattr(result.proposed_browse, attr)
    assert result.model_dump(mode="json")
    assert_no_execution_surface(result.decision)
