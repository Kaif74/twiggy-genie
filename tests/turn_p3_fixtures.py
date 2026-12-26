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
from tests.turn_p2_fixtures import result_set, snapshot, card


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
):
    return {
        "dish_id": dish_id,
        "name": name,
        "restaurant": restaurant,
        "variant": variant,
        "unit_price": price,
        "veg_type": veg_type,
        "allergens": list(allergens),
        "jain_friendly": jain_friendly,
        "available": available,
        "open": open,
        "spice_level": spice_level,
        "rating": rating,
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
):
    return {
        "actor": actor,
        "cart": cart,
        "scope_key": scope_key,
        "generation": generation,
        "chat_revision": chat_revision,
        "cart_revision": cart_revision,
        "is_group": is_group,
        "is_host": is_host,
        "is_member": is_member,
        "closed": closed,
        "original_text": original_text,
        "rules": rules or {},
        "actor_diet": actor_diet,
        "saved_budget": saved_budget,
        "hard_cap": hard_cap,
        "extra_budget": extra_budget,
        "lines": list(lines or []),
        "menu": list(menu if menu is not None else [dish()]),
    }


def mutate(operation="add", **overrides):
    value = {
        "reason": "action_ready",
        "operation": operation,
        "status": "hypothetical",
        "preconditions": ("current_scope", "current_revision"),
    }
    value.update(overrides)
    return Resolution(decision=WouldMutateDecision(**value))


def clarify(reason="no_active_question", field=None):
    return Resolution(
        decision=ClarifyDecision(reason=reason, required_field=field)
    )


def reject(reason="unsupported_action"):
    return Resolution(decision=RejectDecision(reason=reason))


def read_plan():
    return Resolution(
        decision=ReadPlanDecision(reason="browse_new", browse=None)
    )


def ack():
    return Resolution(decision=AckDecision(ack_kind="acknowledge", reason="acknowledged"))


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
