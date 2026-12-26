"""Consolidated P2 correction regressions: origin, state losslessness and resolver boundaries."""

from __future__ import annotations

import pytest

from genie import state_resolver as sr
from genie import turn_context as tc
from genie.turn_types import ProposedTurnV1
from tests import turn_p2_fixtures as p


def context(**kw):
    return tc.build_turn_context(p.snapshot(**kw))


def resolve(a, c, text):
    return sr.resolve_state(p.proposal(a), c, text)


def refused(result):
    assert result.decision.kind in ("clarify", "reject") or (
        result.decision.kind == "would_mutate"
        and result.decision.status == "blocked"
    ), result


def test_malformed_and_cyclic_proposals_fail_closed():
    assert sr.resolve_state(
        ProposedTurnV1.model_construct(), context(), "show food"
    ).decision.kind == "reject"
    cyclic = p.proposal(p.greeting())
    object.__setattr__(cyclic, "acts", (cyclic,))
    assert sr.resolve_state(cyclic, context(), "hi").decision.kind == "reject"


@pytest.mark.parametrize(
    "key", [
        "quantity", "cuisine", "diet", "duration", "spice", "money",
        "ranking", "dish_rating", "restaurant_rating", "subject", "rating",
        "venue",
    ],
)
def test_keep_patches_preserve_value_and_provenance_exactly(key):
    ctx = context(state={
        "browse_context": p.browse_raw(
            query="dosa", quantity=2, provenance={"quantity": "inherited"}
        )
    })
    result = resolve(p.refine_act({key: {"kind": "keep"}}), ctx, "refine")
    assert result.decision.kind == "read_plan"
    assert result.decision.browse.provenance == ctx.browse_context.provenance
    assert result.decision.browse.quantity == 2


def test_internal_browse_serialization_preserves_exclusive_ranking_and_bounds():
    browse = tc.BrowseState(
        money={
            "minimum": 180,
            "maximum": 250,
            "minimum_inclusive": False,
            "maximum_inclusive": False,
            "scope": "remaining",
        },
        add_on=True,
        min_dish_rating=3.5,
        max_dish_rating=4.5,
        min_restaurant_rating=3.0,
        max_restaurant_rating=4.0,
        ranking_mode="fastest",
        exclude_cheapest=True,
    )
    dumped = browse.model_dump(mode="json")
    assert dumped["money"]["minimum_inclusive"] is False
    assert dumped["money"]["maximum_inclusive"] is False
    assert dumped["max_dish_rating"] == 4.5
    assert dumped["max_restaurant_rating"] == 4.0
    assert dumped["ranking_mode"] == "fastest"
    minimal = browse.to_minimal()
    assert minimal.money.minimum_inclusive is False
    assert minimal.money.maximum_inclusive is False
    assert minimal.dish_rating.maximum == 4.5
    assert minimal.restaurant_rating.maximum == 4.0
    assert minimal.ranking.mode == "fastest"
    assert minimal.ranking.exclude_cheapest is True


def test_remaining_to_total_clears_add_on():
    ctx = context(state={
        "browse_context": p.browse_raw(
            query="dosa",
            money={"maximum": 150, "scope": "remaining"},
            add_on=True,
        )
    })
    result = resolve(
        p.refine_act({
            "money": p.set_patch(p.money_value(maximum=250), "250", "money")
        }, quote="under 250"),
        ctx,
        "under 250",
    )
    assert result.decision.browse.money.scope == "total"
    assert result.decision.browse.add_on is False


def test_minimum_duration_and_rating_range_are_not_flattened():
    ctx = context(state={"browse_context": p.browse_raw(query="dosa")})
    duration = resolve(
        p.refine_act({
            "duration": p.set_patch(
                {"minimum_minutes": 20}, "20", "time"
            )
        }, quote="at least 20 minutes"),
        ctx,
        "at least 20 minutes",
    )
    assert duration.decision.browse.minimum_minutes == 20
    assert duration.decision.browse.minutes is None
    assert duration.decision.browse.to_minimal().duration.minimum_minutes == 20
    assert duration.decision.browse.to_minimal().duration.maximum_minutes is None

    rating = resolve(
        p.refine_act({
            "rating": p.set_patch(
                {"minimum": 3.5, "maximum": 4.5, "subject": "dish"},
                "3.5 to 4.5",
                "rating",
            )
        }, quote="3.5 to 4.5"),
        ctx,
        "3.5 to 4.5",
    )
    assert rating.decision.browse.min_dish_rating == 3.5
    assert rating.decision.browse.max_dish_rating == 4.5
    assert rating.decision.browse.to_minimal().dish_rating.maximum == 4.5


def test_missing_card_future_card_and_wrong_owner_result_cannot_gain_authority():
    no_cards = context(state={"result_set": p.result_set(options=["D0505"])})
    refused(resolve(p.add_act(p.target_current()), no_cards, "add it"))

    future = context(
        state={"result_set": p.two_card_result(origin_revision=90)},
        visible_cards=p.two_cards(),
    )
    assert not future.visible_options
    refused(resolve(p.add_act(p.target_ordinal(1)), future, "add it"))

    foreign = context(
        actor="u2",
        cart="u2",
        scope_key="other",
        state={"result_set": p.two_card_result()},
        visible_cards=p.two_cards(),
    )
    assert foreign.result_issue == "stale_scope"
    refused(resolve(
        p.add_act(p.target_named_dish("Vada Pav", quote="Vada Pav"), quote="add one Vada Pav"),
        foreign,
        "add one Vada Pav",
    ))

    wrong_qty = context(
        state={"result_set": p.two_card_result(quantity=3)},
        visible_cards=p.two_cards(),
    )
    assert not wrong_qty.visible_options
    refused(resolve(p.add_act(p.target_ordinal(1)), wrong_qty, "add first"))


def test_line_candidates_are_filtered_and_keep_displayed_aliases():
    lines = [
        p.own_line(),
        p.own_line("line-2", "D0522", "Masala Dosa"),
        p.own_line(line_id="line-3", dish_id="D0777"),
    ]
    result = resolve(
        p.remove_act(p.target_named_line("Vada Pav", quote="Vada Pav"), quote="remove"),
        context(own_lines=lines),
        "remove Vada Pav",
    )
    assert result.decision.kind == "clarify"
    assert [c.alias for c in result.proposed_question.candidates] == ["L1", "L3"]
    assert {c.private_id for c in result.proposed_question.candidates} == {"line-1", "line-3"}


def test_wrong_venue_and_variant_do_not_match_owned_line():
    result = resolve(
        p.remove_act(
            p.target_named_dish("Vada Pav", venue="Venue B", variant="jumbo", quote="Vada Pav"),
            quote="remove",
        ),
        context(own_lines=[p.own_line(restaurant="Venue A", variant="mini")]),
        "remove jumbo Vada Pav from Venue B",
    )
    refused(result)


def test_ambiguous_single_line_cannot_trust_model_alias_without_literal_grounding():
    lines = [p.own_line(), p.own_line("line-2", "D0522", "Masala Dosa")]
    refused(resolve(
        p.set_total_act(p.target_single_line(), 2),
        context(own_lines=lines),
        "make it 2",
    ))
    grounded = resolve(
        p.remove_act(p.target_single_line("L1", quote="first"), quote="remove"),
        context(own_lines=lines),
        "remove first",
    )
    assert grounded.decision.kind == "would_mutate"
    assert grounded.decision.operation == "remove"


def test_budget_question_lineage_survives_new_request_digest():
    first = resolve(p.budget_act(quote="change my budget"), context(), "change my budget")
    question = first.proposed_question
    assert question is not None
    pending = context(
        state={"pending": question.model_dump(mode="json")},
        chat_revision=6,
        request_digest="second",
    )
    second = resolve(
        p.budget_act(scope="order_hard_cap", quote="for this order"),
        pending,
        "for this order",
    )
    assert second.decision.kind == "clarify"
    assert second.decision.required_field == "budget_amount"
    assert second.proposed_question.fields.budget_scope == "order_hard_cap"
    assert second.proposed_question.question_id != question.question_id
    assert second.proposed_question.created_at == question.created_at
    assert second.proposed_question.request_digest == question.request_digest
    assert any(
        item.request_digest == "req-digest-1" for item in second.proposed_question.field_evidence
    )
    assert any(
        item.request_digest == "second" and item.field == "budget_scope"
        for item in second.proposed_question.field_evidence
    )


def test_tampered_future_expired_foreign_and_revision_jump_pending_are_rejected():
    question = resolve(
        p.budget_act(amount=1000), context(), "change my budget limit to 1000"
    ).proposed_question
    assert question is not None
    raw = question.model_dump(mode="json")
    tampered = {**raw, "fields": {**raw["fields"], "budget_amount": 900}}
    cases = [
        (context(state={"pending": tampered}, chat_revision=6, request_digest="new"), "invalid"),
        (context(state={"pending": raw}, now=question.created_at - 10, chat_revision=6, request_digest="new"), "invalid"),
        (context(state={"pending": raw}, now=question.created_at + 300, chat_revision=6, request_digest="new"), "expired"),
        (context(actor="u2", state={"pending": raw}, chat_revision=6, request_digest="new"), "stale_scope"),
        (context(state={"pending": raw}, chat_revision=25, request_digest="new"), "stale_revision"),
    ]
    for ctx, issue in cases:
        assert ctx.pending_issue == issue
        refused(resolve(
            p.budget_act(scope="order_hard_cap", quote="for this order"),
            ctx,
            "for this order",
        ))


def test_set_total_question_then_remove_does_not_inherit_quantity_or_consume_old_question():
    lines = [
        p.own_line(),
        p.own_line("line-2", "D0522", "Masala Dosa"),
        p.own_line(line_id="line-3", dish_id="D0777"),
    ]
    asked = resolve(
        p.set_total_act(
            p.target_named_line("Vada Pav", quote="Vada Pav"), 2, "make"
        ),
        context(own_lines=lines),
        "make Vada Pav 2",
    )
    assert asked.proposed_question is not None
    pending = context(
        own_lines=lines,
        state={"pending": asked.proposed_question.model_dump(mode="json")},
        chat_revision=6,
        request_digest="r2",
    )
    result = resolve(
        p.remove_act(p.target_single_line("L1", quote="first"), quote="remove"),
        pending,
        "remove first",
    )
    assert result.decision.kind == "would_mutate"
    assert result.decision.operation == "remove"
    assert result.decision.quantity is None
    assert result.pending_action == "clear"


def test_memory_consent_blocks_all_history_and_inherited_history():
    for mode in ("usual", "untried", "favorite", "last", "unspecified"):
        refused(resolve(
            {"kind": "read_history", "scope": mode, "evidence": p.ev("history", "scope")},
            context(memory_enabled=False),
            "history",
        ))
    inherited = context(
        memory_enabled=False,
        state={"browse_context": p.browse_raw(query="dosa", provenance={"query": "inherited"})},
    )
    assert inherited.browse_context is None
    assert inherited.browse_issue == "disabled_memory"
    history = context(
        memory_enabled=False,
        state={"browse_context": p.browse_raw(history_mode="usual")},
    )
    assert history.browse_context is None or history.browse_context.history_mode is None


def test_acknowledgment_carry_forward_preserves_pending_lineage_across_one_turn():
    first = resolve(
        p.budget_act(amount=1000), context(), "change my budget limit to 1000"
    ).proposed_question
    assert first is not None
    pending = context(
        state={"pending": first.model_dump(mode="json")},
        chat_revision=6,
        request_digest="second",
    )
    ack = resolve(p.acknowledge("Hmm, okay"), pending, "Hmm, okay")
    assert ack.carried_question is not None
    carried = ack.carried_question.model_dump(mode="json")
    next_ctx = context(
        state={"pending": carried},
        chat_revision=7,
        request_digest="third",
    )
    assert next_ctx.pending is not None
    assert next_ctx.pending_issue is None
