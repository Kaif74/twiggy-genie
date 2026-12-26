"""Pure immutable authoritative facts and P2 resolutions for P3 compiler tests."""

from __future__ import annotations

from genie.state_resolver import (
    AckDecision,
    ClarifyDecision,
    ReadPlanDecision,
    RejectDecision,
    Resolution,
    WouldMutateDecision,
)
from genie.turn_context import OperationOrigin
from tests.turn_p2_fixtures import NOW, card, result_set, snapshot


def dish(
    dish_id="D0505",
    name="Vada Pav",
    restaurant="Dosa Cafe 21",
    variant=None,
    price=92,
    veg_type="veg",
    allergens=(),
    jain_friendly=True,
    available=True,
    open=True,
    spice_level=2,
    rating=4.5,
    restaurant_id=None,
    restaurant_rating=4.5,
    eta_minutes=20,
    city="Delhi",
    cuisine="Street Food",
):
    return {
        "dish_id": dish_id,
        "name": name,
        "restaurant": restaurant,
        "restaurant_id": restaurant if restaurant_id is None else restaurant_id,
        "variant": variant,
        "unit_price": price,
        "veg_type": veg_type,
        "allergens": list(allergens),
        "jain_friendly": jain_friendly,
        "available": available,
        "open": open,
        "spice_level": spice_level,
        "rating": rating,
        "restaurant_rating": restaurant_rating,
        "eta_minutes": eta_minutes,
        "city": city,
        "cuisine": cuisine,
    }


def line(
    line_id="line-1",
    dish_id="D0505",
    label="Vada Pav",
    quantity=1,
    contributor="u1",
    shared=False,
    line_total=92,
    restaurant="Dosa Cafe 21",
    variant=None,
):
    return {
        "line_id": line_id,
        "dish_id": dish_id,
        "label": label,
        "quantity": quantity,
        "contributor": contributor,
        "shared": shared,
        "line_total": line_total,
        "restaurant": restaurant,
        "variant": variant,
    }


def facts(
    *,
    actor="u1",
    cart="u1",
    scope_key="scope-a",
    generation=1,
    chat_revision=5,
    cart_revision=2,
    policy_version=1,
    profile_version=1,
    membership_version=1,
    is_group=False,
    is_host=True,
    is_member=True,
    closed=False,
    original_text="add it",
    rules=None,
    actor_diet=None,
    saved_budget=500,
    hard_cap=1000,
    extra_budget=None,
    lines=None,
    menu=None,
    group_member_diets=(),
    member_diets_by_actor=(),
    delivery_city="Delhi",
    menu_complete=False,
):
    return {
        "actor": actor,
        "cart": cart,
        "scope_key": scope_key,
        "generation": generation,
        "chat_revision": chat_revision,
        "cart_revision": cart_revision,
        "policy_version": policy_version,
        "profile_version": profile_version,
        "membership_version": membership_version,
        "is_group": is_group,
        "is_host": is_host,
        "is_member": is_member,
        "closed": closed,
        "original_text": original_text,
        "rules": {
            "diet": None,
            "allergens": [],
            "unverified_food_restriction": False,
            "max_eta_minutes": None,
            **(rules or {}),
        },
        "actor_diet": actor_diet,
        "saved_budget": saved_budget,
        "hard_cap": hard_cap,
        "extra_budget": extra_budget,
        "lines": list(lines or []),
        "menu": list(menu if menu is not None else [dish()]),
        "group_member_diets": list(group_member_diets),
        "member_diets_by_actor": list(member_diets_by_actor),
        "delivery_city": delivery_city,
        "menu_complete": menu_complete,
    }


def default_origin():
    return OperationOrigin(
        actor="u1",
        cart="u1",
        scope_key="scope-a",
        generation=1,
        chat_revision=5,
        cart_revision=2,
        request_key="req-digest-1",
        payload_fingerprint="payload-req-digest-1",
        policy_version=1,
        profile_version=1,
        membership_version=1,
        memory_enabled=True,
        memory_epoch=0,
        now=NOW,
    )


def mutate(operation="add", **overrides):
    value = {
        "reason": "action_ready",
        "operation": operation,
        "status": "hypothetical",
        "preconditions": ("current_scope", "current_revision"),
        "origin": default_origin(),
    }
    value.update(overrides)
    return Resolution(decision=WouldMutateDecision(**value))


def clarify(reason="no_active_question", field=None):
    return Resolution(decision=ClarifyDecision(reason=reason, required_field=field))


def reject(reason="unsupported_action"):
    return Resolution(decision=RejectDecision(reason=reason))


def read_plan():
    return Resolution(decision=ReadPlanDecision(reason="browse_new", browse=None))


def ack():
    return Resolution(
        decision=AckDecision(ack_kind="acknowledge", reason="acknowledged")
    )


def context(
    *,
    state=None,
    visible_cards=None,
    own_lines=None,
    **overrides,
):
    return snapshot(
        state=state,
        visible_cards=visible_cards,
        own_lines=own_lines,
        **overrides,
    )


def result_context(dish_id="D0505", **overrides):
    opts = overrides.pop("options", (dish_id,))
    return snapshot(
        state={"result_set": result_set(options=opts, expires=1200.0)},
        visible_cards=[card(dish_id)],
        **overrides,
    )


__all__ = [
    "AckDecision",
    "ClarifyDecision",
    "ReadPlanDecision",
    "RejectDecision",
    "Resolution",
    "WouldMutateDecision",
    "ack",
    "card",
    "clarify",
    "context",
    "dish",
    "facts",
    "line",
    "mutate",
    "read_plan",
    "reject",
    "result_context",
    "result_set",
    "snapshot",
]


def actual(utterance, act, *, fact_snapshot=None, ctx_snapshot=None):
    """Exercise the genuine pure P1→P2→P3 boundary (never manufacture authority)."""
    from genie import state_resolver, turn_compiler, turn_context
    from tests.turn_p2_fixtures import proposal

    fact_snapshot = facts() if fact_snapshot is None else dict(fact_snapshot)
    fact_snapshot["original_text"] = utterance
    if ctx_snapshot is None:
        own = [
            {
                key: item[key]
                for key in (
                    "line_id",
                    "dish_id",
                    "label",
                    "quantity",
                    "line_total",
                    "variant",
                    "restaurant",
                )
            }
            for item in fact_snapshot["lines"]
            if item["contributor"] == fact_snapshot["actor"] and not item["shared"]
        ]
        cards = [
            card(
                item["dish_id"],
                item["name"],
                item["restaurant"],
                item["unit_price"],
                item["eta_minutes"],
                variant=item["variant"],
            )
            for item in fact_snapshot["menu"]
        ]
        ctx_snapshot = snapshot(
            state={
                "result_set": result_set(options=[item["dish_id"] for item in cards])
            }
            if cards
            else {},
            visible_cards=cards,
            own_lines=own,
        )
    context_obj = turn_context.build_turn_context(ctx_snapshot)
    resolution = state_resolver.resolve_state(proposal(act), context_obj, utterance)
    facts_obj = turn_compiler.AuthoritativeFacts.model_validate(fact_snapshot)
    return (
        turn_compiler.compile_plan(resolution, context_obj, facts_obj),
        context_obj,
        facts_obj,
    )


def add_exact(text="add it", *, dish_id=None, qty=None, count_quote=None):
    from tests import turn_p2_fixtures as p

    target = (
        p.target_explicit(dish_id, quote=dish_id)
        if dish_id
        else p.target_current(quote="it")
    )
    act = p.add_act(target, count=qty, quote=text)
    if qty is not None and count_quote:
        act["count"]["evidence"] = p.ev(count_quote, "quantity")
    return act


def line_act(operation, text, *, name="Vada Pav", amount=None, replacement=None):
    from tests import turn_p2_fixtures as p

    target = p.target_named_line(name, quote=name)
    if operation == "swap":
        return p.swap_act(
            target, p.target_named_dish(replacement, quote=replacement), quote=text
        )
    if operation == "remove":
        return p.remove_act(target, quote=text)
    make = {
        "set_total": p.set_total_act,
        "increment": p.increment_act,
        "decrement": p.decrement_act,
        "multiply": p.multiply_act,
    }[operation]
    return make(target, amount, quote=text)
