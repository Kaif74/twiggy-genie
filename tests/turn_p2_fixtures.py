"""Synthetic immutable snapshots and strict P1 proposals for P2 pure tests."""

from __future__ import annotations

import copy

from genie import turn_types as tt
from genie.turn_context import question_id_for

NOW = 1000.0
REQUEST_DIGEST = "req-digest-1"


def ev(quote, role="action", occurrence=None):
    value = {"quote": quote, "role": role}
    if occurrence is not None:
        value["occurrence"] = occurrence
    return value


def proposal(*acts, language="en"):
    return tt.ProposedTurnV1.model_validate(
        {"schema_version": 1, "language": language, "acts": list(acts)}
    )


def card(
    did="D0505",
    label="Vada Pav",
    restaurant="Dosa Cafe 21",
    price=92,
    eta=20,
    quantity=1,
    variant=None,
):
    return {
        "dish_id": did,
        "label": label,
        "restaurant": restaurant,
        "unit_price": price,
        "eta_minutes": eta,
        "quantity": quantity,
        "variant": variant,
    }


def own_line(
    line_id="line-1",
    dish_id="D0505",
    label="Vada Pav",
    quantity=1,
    line_total=92,
    variant=None,
    restaurant=None,
):
    return {
        "line_id": line_id,
        "dish_id": dish_id,
        "label": label,
        "quantity": quantity,
        "line_total": line_total,
        "variant": variant,
        "restaurant": restaurant,
    }


def browse_raw(**overrides):
    value = {
        "query": "",
        "topic_status": "resolved",
        "cuisine": "",
        "restaurant": "",
        "spend": None,
        "money": None,
        "add_on": False,
        "quantity": 1,
        "spice": "any",
        "language": "en",
        "lowest_total": None,
        "minutes": None,
        "min_spice": None,
        "max_spice": None,
        "min_dish_rating": None,
        "min_restaurant_rating": None,
        "rating_pending": None,
        "exclude_cheapest": False,
        "excluded_cheapest_price": None,
        "diet": None,
        "city": None,
        "restaurant_id": None,
        "excluded_restaurant": None,
        "excluded_dish": None,
        "history_mode": None,
        "exclude_last": False,
        "venues": [],
        "provenance": {},
    }
    value.update(overrides)
    return value


def result_set(
    options=("D0505", "D0522"),
    *,
    generation=1,
    origin_revision=5,
    cart_revision=2,
    quantity=1,
    spend=None,
    frame=None,
    expires=1200.0,
    result_id="rs-1",
    personalization_epoch=None,
    actor="u1",
    cart="u1",
    scope_key="scope-a",
):
    value = {
        "id": result_id,
        "options": list(options),
        "generation": generation,
        "origin_revision": origin_revision,
        "cart_revision": cart_revision,
        "quantity": quantity,
        "spend": spend,
        "frame": frame if frame is not None else {},
        "expires": expires,
        "actor": actor,
        "cart": cart,
        "scope_key": scope_key,
    }
    if personalization_epoch is not None:
        value["personalization_epoch"] = personalization_epoch
    return value


def read_offer_raw(**overrides):
    value = {
        "version": 2,
        "kind": "read_offer",
        "actor": "u1",
        "cart": "u1",
        "revision": 2,
        "expires_at": 1200.0,
        "purpose": "browse",
        "limit": 250,
        "available": None,
        "browse_spend": 250,
        "quantity": 1,
        "allow_other_dish": False,
        "query": "dosa",
        "cuisine": "",
        "restaurant": "",
        "min_spice": None,
        "max_spice": None,
        "browse_task": None,
    }
    value.update(overrides)
    return value


def budget_question_raw(**overrides):
    value = {
        "version": 2,
        "kind": "budget_challenge",
        "actor": "u1",
        "cart": "u1",
        "revision": 2,
        "expires_at": 1200.0,
        "args": {
            "operation": "add",
            "dish_id": "D0505",
            "line_id": None,
            "quantity": 2,
            "expected_revision": 2,
            "cart_id": "u1",
            "shared": False,
            "constraints": None,
            "budget_approval": "tok-secret",
        },
        "total": 184,
        "limit": 119,
    }
    value.update(overrides)
    return value


def checkout_first_raw(**overrides):
    value = {
        "version": 2,
        "kind": "checkout_first",
        "actor": "u1",
        "cart": "u1",
        "revision": 2,
        "expires_at": 1200.0,
        "confirmation_id": "confirm-secret",
        "total": 184,
    }
    value.update(overrides)
    return value


def checkout_second_raw(**overrides):
    value = checkout_first_raw(
        kind="checkout_second",
        second_confirmation_id="second-secret",
    )
    value.update(overrides)
    return value


def quantity_question_raw(**overrides):
    value = {
        "version": 2,
        "kind": "quantity_line",
        "actor": "u1",
        "cart": "u1",
        "revision": 2,
        "expires_at": 1200.0,
        "lines": [
            {"line_id": "l1", "dish_id": "D0505", "name": "Vada Pav"},
            {"line_id": "l2", "dish_id": "D0522", "name": "Dosa"},
        ],
        "operation": "set_total",
        "quantity": 3,
    }
    value.update(overrides)
    return value


def swap_question_raw(**overrides):
    value = {
        "version": 2,
        "kind": "swap_line",
        "actor": "u1",
        "cart": "u1",
        "revision": 2,
        "expires_at": 1200.0,
        "lines": [
            {"line_id": "l1", "dish_id": "D0505", "name": "Vada Pav"},
            {"line_id": "l2", "dish_id": "D0522", "name": "Dosa"},
        ],
        "text": "swap it",
        "intent": {
            "query": "dosa",
            "restaurant": "",
            "cuisine": "",
            "diet": None,
            "allergens": [],
            "spend": None,
            "money": None,
            "minutes": None,
            "quantity": 1,
            "spice": "any",
            "mode": "swap",
            "language": "en",
            "clarify_message": "",
        },
    }
    value.update(overrides)
    return value


def v2_pending_cases():
    return [
        ("read_offer", read_offer_raw()),
        ("budget", budget_question_raw()),
        ("checkout_first", checkout_first_raw()),
        ("checkout_second", checkout_second_raw()),
        ("quantity", quantity_question_raw()),
        ("swap", swap_question_raw()),
    ]


def card_candidate(
    alias,
    did,
    label,
    restaurant,
    price,
    eta,
    quantity=1,
    variant=None,
):
    return {
        "kind": "card",
        "alias": alias,
        "private_id": did,
        "label": label,
        "restaurant": restaurant,
        "variant": variant,
        "unit_price": price,
        "eta_minutes": eta,
        "quantity": quantity,
        "currency": "INR",
    }


def line_candidate(
    alias,
    line_id,
    dish_id,
    label,
    quantity=1,
    line_total=92,
    variant=None,
):
    return {
        "kind": "line",
        "alias": alias,
        "private_id": line_id,
        "dish_id": dish_id,
        "label": label,
        "variant": variant,
        "quantity": quantity,
        "line_total": line_total,
        "currency": "INR",
    }


def fields(
    *,
    quantity=None,
    quantity_operation=None,
    budget_scope=None,
    budget_change=None,
    budget_amount=None,
):
    return {
        "quantity": quantity,
        "quantity_operation": quantity_operation,
        "budget_scope": budget_scope,
        "budget_change": budget_change,
        "budget_amount": budget_amount,
    }


def field_evidence(field="action", value="action=add", role="action"):
    return {
        "field": field,
        "value": value,
        "role": role,
        "request_digest": REQUEST_DIGEST,
        "action_evidence_valid": True,
    }


def v3_raw(
    kind="which_card",
    *,
    question_id=None,
    actor="u1",
    cart="u1",
    view_scope_hash="scope-a",
    generation=1,
    issue_turn_revision=5,
    expected_cart_revision=2,
    created_at=1000.0,
    expires_at=1200.0,
    history_epoch=None,
    attempts=0,
    original_intent="add",
    fields_value=None,
    field_evidence_value=None,
    requested_field="card",
    candidates=None,
    origin_result=None,
    origin_line=None,
    source_frame=None,
    request_digest=REQUEST_DIGEST,
):
    fields_payload = fields_value if fields_value is not None else fields()
    if question_id is None:
        question_id = question_id_for(
            actor=actor,
            cart=cart,
            scope_key=view_scope_hash,
            generation=generation,
            issue_turn_revision=issue_turn_revision,
            cart_revision=expected_cart_revision,
            request_digest=request_digest,
            kind=kind,
            requested_field=requested_field,
            original_intent=original_intent,
            fields=fields_payload,
        )
    value = {
        "version": 3,
        "kind": kind,
        "question_id": question_id,
        "actor": actor,
        "cart": cart,
        "view_scope_hash": view_scope_hash,
        "generation": generation,
        "issue_turn_revision": issue_turn_revision,
        "expected_cart_revision": expected_cart_revision,
        "created_at": created_at,
        "expires_at": expires_at,
        "history_epoch": history_epoch,
        "attempts": attempts,
        "original_intent": original_intent,
        "fields": fields_payload,
        "field_evidence": (
            field_evidence_value
            if field_evidence_value is not None
            else [field_evidence()]
        ),
        "request_digest": request_digest,
        "requested_field": requested_field,
        "candidates": list(candidates or []),
        "origin_result": origin_result,
        "origin_line": origin_line,
        "source_frame": source_frame,
    }
    return value


def snapshot(
    *,
    actor="u1",
    cart="u1",
    scope_key="scope-a",
    generation=1,
    chat_revision=5,
    cart_revision=2,
    now=NOW,
    memory_enabled=True,
    memory_epoch=0,
    request_digest=REQUEST_DIGEST,
    request_key=None,
    payload_fingerprint=None,
    policy_version=1,
    profile_version=1,
    membership_version=1,
    state=None,
    visible_cards=None,
    own_lines=None,
):
    return {
        "actor": actor,
        "cart": cart,
        "scope_key": scope_key,
        "generation": generation,
        "chat_revision": chat_revision,
        "cart_revision": cart_revision,
        "now": now,
        "memory_enabled": memory_enabled,
        "memory_epoch": memory_epoch,
        "request_digest": request_digest,
        "request_key": request_digest if request_key is None else request_key,
        "payload_fingerprint": (
            f"payload-{request_digest}"
            if payload_fingerprint is None
            else payload_fingerprint
        ),
        "policy_version": policy_version,
        "profile_version": profile_version,
        "membership_version": membership_version,
        "state": copy.deepcopy(state or {}),
        "visible_cards": copy.deepcopy(visible_cards or []),
        "own_lines": copy.deepcopy(own_lines or []),
    }


def two_card_result(**overrides):
    return result_set(
        options=("D0505", "D0522"),
        **overrides,
    )


def two_cards():
    return [
        card("D0505", "Vada Pav", "Dosa Cafe 21", 92, 20),
        card("D0522", "Masala Dosa", "Dosa Cafe 21", 140, 25),
    ]


def named_subject(name):
    return {"kind": "named", "name": name}


def category_subject(category):
    return {"kind": "category", "category": category}


def broad_subject():
    return {"kind": "broad_availability"}


def unresolved_subject():
    return {"kind": "unresolved"}


def set_patch(value, quote, role):
    return {"kind": "set", "value": value, "evidence": ev(quote, role)}


def clear_patch(quote, role):
    return {"kind": "clear", "evidence": ev(quote, role)}


def money_value(minimum=None, maximum=None, scope="total"):
    value = {
        "currency": "INR",
        "minimum_inclusive": True,
        "maximum_inclusive": True,
        "scope": scope,
    }
    if minimum is not None:
        value["minimum"] = minimum
    if maximum is not None:
        value["maximum"] = maximum
    return value


def browse_act(subject, patches=None, quote="show"):
    value = {
        "kind": "browse",
        "subject": subject,
        "evidence": ev(quote),
    }
    if patches is not None:
        value["patches"] = patches
    return value


def refine_act(patches, quote="refine"):
    return {"kind": "refine", "patches": patches, "evidence": ev(quote)}


def target_current(quote="add it"):
    return {"kind": "current_single_result", "evidence": ev(quote, "target")}


def target_ordinal(ordinal, quote="the second one"):
    return {
        "kind": "displayed_ordinal",
        "ordinal": ordinal,
        "evidence": ev(quote, "target"),
    }


def target_single_line(alias="L1", quote="make it 2"):
    return {
        "kind": "single_own_line",
        "alias": alias,
        "evidence": ev(quote, "target"),
    }


def target_named_line(name, alias=None, quote="vada pav"):
    value = {
        "kind": "named_own_line",
        "name": name,
        "evidence": ev(quote, "target"),
    }
    if alias is not None:
        value["alias"] = alias
    return value


def target_named_dish(name, venue=None, variant=None, quote="dosa"):
    value = {
        "kind": "named_dish",
        "name": name,
        "evidence": ev(quote, "target"),
    }
    if venue is not None:
        value["venue"] = venue
    if variant is not None:
        value["variant"] = variant
    return value


def target_explicit(code, quote="add D0505"):
    return {
        "kind": "explicit_code",
        "code": code,
        "evidence": ev(quote, "target"),
    }


def target_unresolved(quote="it"):
    return {"kind": "unresolved", "evidence": ev(quote, "target")}


def add_act(target, *, count=None, quote="add it"):
    value = {
        "kind": "add",
        "target": target,
        "action_evidence": ev(quote),
    }
    if count is not None:
        value["count"] = {"value": count, "evidence": ev(str(count), "quantity")}
    return value


def set_total_act(target, count, quote="make it 2"):
    return {
        "kind": "set_total",
        "target": target,
        "count": {"value": count, "evidence": ev(str(count), "quantity")},
        "action_evidence": ev(quote),
    }


def increment_act(target, delta, quote="one more"):
    return {
        "kind": "increment",
        "target": target,
        "delta": {"value": delta, "evidence": ev(str(delta), "quantity")},
        "action_evidence": ev(quote),
    }


def decrement_act(target, delta, quote="one less"):
    return {
        "kind": "decrement",
        "target": target,
        "delta": {"value": delta, "evidence": ev(str(delta), "quantity")},
        "action_evidence": ev(quote),
    }


def multiply_act(target, factor, quote="double it"):
    return {
        "kind": "multiply",
        "target": target,
        "factor": {"value": factor, "evidence": ev(str(factor), "quantity")},
        "action_evidence": ev(quote),
    }


def remove_act(target, quote="remove it"):
    return {
        "kind": "remove",
        "target": target,
        "action_evidence": ev(quote),
    }


def swap_act(target, replacement, quote="swap it"):
    return {
        "kind": "swap",
        "target": target,
        "replacement": replacement,
        "action_evidence": ev(quote),
    }


def clear_own_act(quote="clear my cart"):
    return {"kind": "clear_own", "action_evidence": ev(quote)}


def budget_act(
    scope="unspecified",
    change="set",
    amount=None,
    quote="change my budget limit to 1000",
):
    value = {
        "kind": "budget_change",
        "scope": scope,
        "change": change,
        "action_evidence": ev(quote),
    }
    if amount is not None:
        value["amount"] = {"value": amount, "currency": "INR"}
        value["amount_evidence"] = ev(str(amount), "money")
    return value


def pending_answer(decision, quote="yes"):
    return {
        "kind": "pending_answer",
        "decision": decision,
        "evidence": ev(quote),
    }


def acknowledge(quote="Hmm, okay"):
    return {"kind": "acknowledge", "evidence": ev(quote, "ack")}


def greeting(quote="hi"):
    return {"kind": "greeting", "evidence": ev(quote)}


def decline(quote="no thanks"):
    return {"kind": "decline", "evidence": ev(quote)}


def evidence_quotes(value):
    found = []
    if isinstance(value, dict):
        if {"quote", "role"} <= set(value):
            found.append(value["quote"])
        else:
            for item in value.values():
                found.extend(evidence_quotes(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.extend(evidence_quotes(item))
    return found


def utterance_for(proposal_obj):
    quotes = evidence_quotes(proposal_obj.model_dump())
    return " ".join(dict.fromkeys(quotes)) or "ok"
