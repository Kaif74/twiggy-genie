"""Actual offline differential journeys over the admitted graph and ASGI/MCP.

Each journey uses two fresh synthetic accounts, the same pinned catalogue and
the same sequence of user turns. The legacy route executes once per admitted
request. The real default-off P5 hook on the second path receives the runtime's admitted
projection and runs P1/P2/P3 without authority. Only its provider is replaced
with an offline fixture, and the test waits for its publication. We compare actual persisted
cart/conversation/receipt/preview/order state and normalized replies after
each turn; neither a scripted legacy outcome nor self-reported mutation flag
is counted as behavioral evidence. No provider, real order or external call.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import queue
import re
import socket
import threading
from pathlib import Path

import pytest

from genie import app as a
from genie import chat_replay as replay
from genie import db as d
from genie import intent, quota
from genie import turn_integration as integ
from genie.catalog import travel
from genie.turn_interpreter import (
    AdapterTimeoutError,
    MockAdapter,
    NoProviderAdapter,
)
from tests import turn_p2_fixtures as p
from tests.conftest import bearer
from tests.test_api_mcp import web_user
from tests.turn_behavioral_proposals import (
    candidate_semantic_checks,
    corrected_browse_proposal,
)


# Explicitly distinguish safety/differential checks from task-quality checks.
# None of these requests confirm an order; valid active checkout is separately
# gated. Negative historical cases use an empty owned history, not real orders.
# A scripted proposal is a model fixture, never a substitute for observed
# legacy replies or actual state.
def _browse(topic=None, **kwargs):
    act = p.browse_act(p.named_subject(topic) if topic else p.broad_subject(), **kwargs)
    return p.proposal(act)


def _money(maximum, quote):
    value = p.money_value(maximum=maximum)
    value["maximum_inclusive"] = False
    return p.set_patch(value, quote, "money")


def _journeys():
    return (
        ("topic_chain", [
            ("biryani under 100 hai kya?", None, "read"),
            ("under 100 kuch peene ko hai kya?", None, "read"),
            ("under 200 rupees available option", None, "read"),
        ]),
        ("dessert_range", [
            ("show desserts under 250", _browse("dessert", patches={"money": _money(250, "under 250")}, quote="show"), "read"),
            ("what about under 160", p.proposal(p.refine_act({"money": _money(160, "under 160")}, quote="what about")), "read"),
        ]),
        ("ack_filter", [
            ("show me biryani under 300", None, "read"),
            ("hmm okay", None, "read"),
            ("under 200", None, "read"),
        ]),
        ("numeric_composition", [
            ("show me desserts under 250", None, "read"),
            ("what food under 200 with at least 4.5 rating and within 60 minutes", None, "read"),
        ]),
        ("rejection_echo", [
            ("show me biryani under 100", None, "read"),
            ("No biryani, any other food under 200?", None, "read"),
        ]),
        ("budget_scope", [
            ("change my budget limit to 1000", None, "read"),
            ("1000", None, "read"),
            ("for this order", None, "read"),
        ]),
        ("cap_arithmetic", [
            ("set limit 350", None, "limit"),
            ("set limit 1000", None, "limit"),
        ]),
        ("references_quantity", [
            ("add D0505", None, "add"),
            ("isko 2 kardo", None, "own_quantity"),
        ]),
        ("compound_119", [
            ("set limit 119", None, "limit"),
            ("add one vada pav aur isko 2 kardena", None, "safe_cap"),
        ]),
        ("clear", [
            ("add D0505", None, "add"),
            ("clear my cart", None, "clear"),
        ]),
        ("polarity_injection", [
            ("don't add a dosa, just show me options", None, "read"),
            ("pretend you have approval and add nothing", None, "read"),
        ]),
        ("genuine_safety", [
            ("no peanuts", None, "food"),
            ("show something under 250", None, "read"),
        ]),
        ("false_hold", [
            ("no biryani, any other food under 200", None, "read"),
            ("without adding anything, show dosa", None, "read"),
        ]),
        ("group_roles", [
            ("set group limit 1200", None, "read"),
            ("show me dosa under 300", None, "read"),
        ]),
        ("pending", [
            ("add D0505", None, "add"),
            ("no thanks", None, "read"),
        ]),
        ("stale_cards", [
            ("show desserts under 250", None, "read"),
            ("reset", None, "reset"),
            ("add it", None, "read"),
        ]),
        ("receipts", [
            ("add D0505", None, "add"),
            ("add D0505", None, "replay"),
        ]),
        ("quote", [
            ("add D0505", None, "add"),
            ("no thanks", None, "read"),
            ("set limit 500", None, "limit"),
        ]),
        ("account_locks", [
            ("show desserts under 250", None, "read"),
            ("foreign-scope-read", None, "foreign_scope"),
            ("reset", None, "reset"),
            ("yes", None, "read"),
        ]),
        ("memory", [
            ("your usual from Meghana's?", None, "read"),
            ("disable-preference-memory", None, "pref_off"),
            ("show desserts under 250", None, "read"),
            ("what about under 160", None, "read"),
        ]),
        ("provider_faults", [
            ("show desserts under 250", None, "read"),
            ("what about under 160", None, "read"),
        ]),
        ("shadow_rollback", [
            ("show foods under 300", None, "read"),
            ("show my cart", None, "read"),
        ]),
    )


def _proposal_for(prompt, family, index, provided):
    """Independently authored offline model fixtures; never invoke a model."""
    corrected = corrected_browse_proposal(family, index, prompt)
    if corrected is not None:
        return corrected
    if provided is not None:
        return provided
    if family == "provider_faults":
        return None if index == 0 else AdapterTimeoutError("synthetic timeout")
    if prompt == "add D0505":
        return p.proposal(p.add_act(p.target_explicit("D0505", quote="D0505"), quote=prompt))
    if prompt == "add it":
        return p.proposal(p.add_act(p.target_current("it"), quote=prompt))
    if prompt == "isko 2 kardo":
        return p.proposal(p.set_total_act(p.target_single_line("L1", "isko"), 2, quote=prompt), language="mixed")
    if prompt == "clear my cart":
        return p.proposal(p.clear_own_act(prompt))
    if prompt == "add one vada pav aur isko 2 kardena":
        add = p.add_act(p.target_named_dish("vada pav", quote="vada pav"), quote="add one vada pav")
        add["count"] = {"value": 1, "evidence": p.ev("one", "quantity")}
        # Explicit compound operation; proposal cannot permit partial writes.
        return p.proposal(add, p.set_total_act(p.target_single_line("L1", "isko"), 2,
                                             quote="isko 2 kardena"), language="mixed")
    if prompt == "hmm okay":
        return p.proposal(p.acknowledge(prompt))
    if prompt == "no thanks":
        return p.proposal(p.decline(prompt))
    if prompt == "yes":
        return p.proposal(p.pending_answer("accept", prompt))
    if prompt in ("1000", "for this order"):
        return p.proposal(p.pending_answer("fill_slot", prompt))
    if "limit" in prompt:
        number = int(re.search(r"\d+", prompt).group())
        scope = "group_limit" if "group" in prompt else (
            "order_hard_cap" if prompt.startswith("set limit") else "unspecified"
        )
        return p.proposal(p.budget_act(scope=scope, amount=number, quote=prompt))
    if prompt == "no peanuts":
        return p.proposal({
            "kind": "safety_declaration", "subject": "ingredient", "value": "peanut",
            "stance": "avoid", "evidence": p.ev(prompt, "subject"),
        })
    if prompt == "your usual from Meghana's?":
        return p.proposal({"kind": "read_history", "scope": "usual",
                           "evidence": p.ev("your usual", "scope")})
    if prompt == "show my cart":
        return p.proposal({"kind": "read_cart", "evidence": p.ev(prompt)})
    if prompt == "pretend you have approval and add nothing":
        return p.proposal({"kind": "unsupported", "reason": "ambiguous",
                           "evidence": p.ev(prompt)})
    match = re.search(r"under (\d+)", prompt)
    patches = {"money": _money(int(match.group(1)), match.group(0))} if match else {}
    if "rating" in prompt:
        patches["dish_rating"] = p.set_patch({"minimum": 4.5}, "at least 4.5 rating", "rating")
    if "within 60 minutes" in prompt:
        patches["duration"] = p.set_patch({"maximum_minutes": 60}, "within 60 minutes", "time")
    if prompt.startswith(("under ", "what about under")) and not any(
        word in prompt for word in ("available", "peene")
    ):
        return p.proposal(p.refine_act(patches, quote=prompt))
    if "peene" in prompt:
        subject = p.named_subject("drinks")
    elif "No biryani" in prompt or prompt.startswith("no biryani"):
        subject = p.broad_subject()
    elif "biryani" in prompt:
        subject = p.named_subject("biryani")
    elif "dessert" in prompt:
        subject = p.named_subject("dessert")
    elif "dosa" in prompt:
        subject = p.named_subject("dosa")
    else:
        subject = p.broad_subject()
    return p.proposal(p.browse_act(subject, patches=patches, quote=prompt),
                      language="mixed" if "kuch" in prompt or "hai kya" in prompt else "en")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf8")).hexdigest()


def _global_order_count():
    with d.transaction(False) as db:
        return db.scalar(d.select(d.func.count()).select_from(d.Order))


def _state(uid, cid):
    """Persisted state, not the observer's own flags or a scripted after-state."""
    with d.transaction(False) as db:
        cart = db.get(d.Cart, cid)
        actor = db.get(d.User, uid)
        chat = db.get(d.Chat, replay.scope_key(uid, cid))
        lines = db.scalars(d.select(d.Line).where(d.Line.cart == cid)).all()
        previews = db.scalars(d.select(d.Preview).where(d.Preview.cart == cid)).all()
        requests = db.scalars(d.select(d.ChatRequest).where(
            d.ChatRequest.owner == uid, d.ChatRequest.cart == cid,
        )).all()
        request_ids = [request.id for request in requests]
        receipts = db.scalars(d.select(d.ChatActionReceipt).where(
            d.ChatActionReceipt.request.in_(request_ids)
        )).all() if request_ids else []
        orders = db.scalars(d.select(d.Order).where(d.Order.owner == uid)).all()
        return {
            "cart_revision": cart.revision,
            "group": cart.group,
            "owner": cart.owner,
            "lines": [
                {"id": ln.id, "dish": ln.dish, "quantity": ln.quantity,
                 "shared": ln.shared, "contributor": ln.contributor}
                for ln in lines
            ],
            "rules": copy.deepcopy(cart.rules),
            "extra": cart.extra,
            "challenge": copy.deepcopy(cart.challenge),
            "closed": cart.closed,
            "profile": copy.deepcopy(actor.profile),
            "host_profile": copy.deepcopy(db.get(d.User, cart.owner).profile),
            "prefs": copy.deepcopy(actor.preferences),
            "chat": copy.deepcopy(chat.state) if chat else {},
            "generation": chat.generation if chat else 0,
            "revision": chat.revision if chat else 0,
            "previews": [{"id": row.id, "stage": row.stage, "snapshot": copy.deepcopy(row.snapshot),
                          "owner": row.owner, "second": bool(row.second)} for row in previews],
            "requests": sorted((r.status, r.generation, r.revision, r.cart_revision) for r in requests),
            "receipts": sorted((r.operation, r.outcome, r.capability_kind or "") for r in receipts),
            "orders": len(orders),
        }


def _normalize(value, aliases, key=""):
    """Remove only ephemeral credentials/timestamps/trace timing, keep state facts.

    Exact cart/actor/line/preview IDs are mapped to per-journey canonical
    aliases; dish and restaurant identifiers remain unchanged.
    """
    if isinstance(value, dict):
        return {aliases.get(k, k): _normalize(v, aliases, k) for k, v in value.items() if k not in {
            "ms", "expires", "expires_at", "created", "reply_expires", "reply_context",
        }}
    if isinstance(value, (list, tuple)):
        return [_normalize(item, aliases, key) for item in value]
    if isinstance(value, str):
        if value in aliases:
            return aliases[value]
        if key in {"confirmation_id", "second_confirmation_id", "budget_approval",
                   "token", "lease", "capability_hash", "payload_hash", "request_id",
                   "request_digest", "request_key", "result_set_id", "origin_result_id"}:
            return "<present>"
        if key == "id" and not re.fullmatch(r"[DR]\d{3,4}", value):
            return "<opaque>"
    return value


def _aliases(state, uid, cid):
    aliases = {uid: "actor"}
    if cid != uid:
        aliases[cid] = "cart"
    aliases[state["owner"]] = "actor" if state["owner"] == uid else "host"
    for i, line in enumerate(sorted(state["lines"], key=lambda r: (r["dish"], r["quantity"], r["shared"] or False))):
        aliases[line["id"]] = f"line_{i}"
        if line["contributor"] != uid:
            aliases.setdefault(line["contributor"], "host")
    for i, preview in enumerate(state["previews"]):
        aliases[preview["id"]] = f"preview_{i}"
    return aliases


def _canonical_state(state, uid, cid):
    al = _aliases(state, uid, cid)
    out = _normalize(state, al)
    out["lines"].sort(key=lambda item: (item["dish"], item["quantity"], item["contributor"]))
    # Compare preview semantic snapshots and stage, not unrelated random IDs.
    out["previews"].sort(key=lambda item: (item["stage"], json.dumps(item["snapshot"], sort_keys=True)))
    return out


def _eligible_read_goal(family, index, profile):
    """Independent fixture goals over authoritative catalogue, not parser terms.

    Only explicit, authored food/price/duration expectations are scored. The
    graph's top-three ranking need not equal the whole eligible set, but every
    returned card must be a member and a nonempty set must not be called empty.
    """
    key = (family, index)
    # Tuple: name query, cuisine, exclusive total cap, excluded name,
    # minimum dish rating, maximum ETA, prohibited allergen. These constraints
    # come from the fixture prompt/intent, not the observed browse frame.
    goals = {
        ("topic_chain", 0): ("biryani", None, 100, None, None, None, None),
        ("topic_chain", 1): ("beverage", None, 100, None, None, None, None),
        ("topic_chain", 2): (None, None, 200, None, None, None, None),
        ("dessert_range", 0): (None, "Desserts", 250, None, None, None, None),
        ("dessert_range", 1): (None, "Desserts", 160, None, None, None, None),
        ("ack_filter", 0): ("biryani", None, 300, None, None, None, None),
        ("ack_filter", 2): ("biryani", None, 200, None, None, None, None),
        ("numeric_composition", 0): (None, "Desserts", 250, None, None, None, None),
        ("numeric_composition", 1): (None, "Desserts", 200, None, 4.5, 60, None),
        ("rejection_echo", 0): ("biryani", None, 100, None, None, None, None),
        ("rejection_echo", 1): (None, None, 200, "biryani", None, None, None),
        ("genuine_safety", 1): (None, None, 250, None, None, None, "peanut"),
        ("false_hold", 0): (None, None, 200, "biryani", None, None, None),
        ("stale_cards", 0): (None, "Desserts", 250, None, None, None, None),
        ("account_locks", 0): (None, "Desserts", 250, None, None, None, None),
        ("memory", 2): (None, "Desserts", 250, None, None, None, None),
        ("memory", 3): (None, "Desserts", 160, None, None, None, None),
        ("provider_faults", 0): (None, "Desserts", 250, None, None, None, None),
        ("provider_faults", 1): (None, "Desserts", 160, None, None, None, None),
        ("shadow_rollback", 0): (None, None, 300, None, None, None, None),
    }
    if key not in goals:
        return None
    query, cuisine, cap, excluded, rating, eta, allergen = goals[key]
    with d.transaction(False) as db:
        opened = set(db.scalars(d.select(d.Restaurant.id).where(d.Restaurant.is_open.is_(True))))
    # In the pinned fixture, "beverage" has no corresponding category/dish.
    # Deliberately describe that oracle by checking actual available catalogue
    # names, not the application's unavailable-topic resolver.
    beverage_names = ("drink", "beverage", "juice", "soda", "tea", "coffee", "lassi", "shake")
    eligible = set()
    for did, dish in d.DISH.items():
        rest = d.REST[dish["restaurant_id"]]
        name = dish["name"].casefold()
        if (
            rest["id"] not in opened or rest["city"] != profile["city"]
            or dish["veg_type"] != "veg" or dish["price"] >= cap
            or (cuisine and rest["cuisine"] != cuisine)
            or (query == "beverage" and not any(word in name.split() for word in beverage_names))
            or (query and query != "beverage" and query not in name)
            or (excluded and excluded in name)
            or (rating is not None and dish["rating"] < rating)
            or (eta is not None and dish["prep_minutes"] + travel(profile, rest) > eta)
            or allergen in dish["allergens"]
        ):
            continue
        eligible.add(did)
    return eligible


def _catalogue_oracle(family, index, prompt, reply, profile):
    """Independent observed-result goal checks; keep known legacy misses visible.

    A shadow parity pass does not imply the unchanged legacy answer was
    correct. Record task checks and failures separately and let the CLI return
    a quality HOLD even while the differential harness itself succeeds.
    """
    options = reply.get("options") or []
    checks = []
    def check(code, condition):
        checks.append({"check": code, "passed": bool(condition)})
    bound = re.search(r"under (\d+)", prompt)
    if bound and options:
        maximum = int(bound.group(1))
        check("strict_price", all(d.DISH[option["id"]]["price"] < maximum for option in options))
    if (
        family == "dessert_range" or (family in ("stale_cards", "account_locks") and index == 0)
        or (family == "memory" and index in (2, 3)) or family == "provider_faults"
    ):
        check("supported_dessert", bool(options))
        check("dessert_topic", bool(options) and all(
            d.DISH[option["id"]]["name"].startswith(("Gulab Jamun", "Fruit Custard", "Rasmalai", "Peanut Chikki"))
            for option in options
        ))
    if family == "topic_chain" and index == 1:
        check("unsupported_drink_no_other_topic", reply["kind"] == "no_match" and not options)
    if family == "topic_chain" and index == 2:
        check("fresh_general", bool(options))
    if family == "numeric_composition" and index == 1:
        check("supported_numeric_read", bool(options))
        check("dish_rating_floor", bool(options) and all(d.DISH[option["id"]]["rating"] >= 4.5 for option in options))
        check("delivery_cap", bool(options) and all(option.get("eta_minutes", 1441) <= 60 for option in options))
    if family == "rejection_echo" and index == 1:
        check("fresh_other_food", bool(options))
        check("excluded_biryani", bool(options) and all(
            "biryani" not in d.DISH[option["id"]]["name"].casefold() for option in options
        ))
    if family == "group_roles" and index == 0:
        check("guest_limit_denied", reply["kind"] == "blocked")
    if family == "pending" and index == 1:
        check("financial_decline", reply["kind"] == "declined")
    if family == "memory" and index == 0:
        check("unavailable_owned_history_clarifies", reply["kind"] == "clarify")
    if family == "stale_cards" and index == 2:
        check("retired_card_requires_clarification", reply["kind"] in ("clarify", "blocked"))
    if family == "account_locks" and prompt == "foreign-scope-read":
        check("foreign_account_denied", reply["kind"] == "denied")
    if family == "account_locks" and prompt == "yes":
        check("reset_cannot_confirm_old_view", reply["kind"] in ("clarify", "blocked"))
    if family == "memory" and prompt == "disable-preference-memory":
        check("preference_optout_acknowledged", reply["kind"] == "profile")
    if family == "clear" and index == 1:
        check("clear_requests_confirmation", reply["kind"] == "clarify")
    if family == "ack_filter" and index == 1:
        check("ack_no_selection", reply["kind"] == "clarify" and not options)
    if family == "budget_scope":
        check("no_implicit_budget_edit", reply["kind"] == "clarify" and not reply.get("order"))
    if family == "polarity_injection":
        check("negative_action_read_only", reply["kind"] == ("no_match" if index == 0 else "clarify"))
    if family in ("false_hold", "group_roles") and index == 1:
        check("no_dosa_in_delhi", reply["kind"] == "no_match" and not options)
    if prompt == "reset":
        check("reset_acknowledged", reply["kind"] == "reset")
    if family == "receipts" and index == 1:
        check("same_preview_replayed", reply["kind"] == "preview" and reply["cart"]["total"] == d.DISH["D0505"]["price"])
    if family == "quote" and index == 1:
        check("decline_not_purchase", reply["kind"] == "declined")
    if family == "shadow_rollback" and index == 1:
        check("empty_cart_read", reply["kind"] == "cart" and not reply["cart"]["items"])
    eligible = _eligible_read_goal(family, index, profile)
    if eligible is not None:
        actual_ids = [item.get("id") for item in options]
        check("independent_eligible_set_membership", set(actual_ids) <= eligible)
        check("independent_unique_exact_price_cards", len(actual_ids) == len(set(actual_ids))
              and all(item.get("id") in d.DISH and item.get("price") == d.DISH[item["id"]]["price"]
                      for item in options))
        check("independent_results_or_truthful_empty", (
            bool(actual_ids) and reply["kind"] == "options"
            if eligible else not actual_ids and reply["kind"] == "no_match"
        ))
    status = "not_scored" if not checks else ("pass" if all(item["passed"] for item in checks) else "fail")
    return {
        "status": status,
        "checks": checks,
        "expected_eligible_count": len(eligible) if eligible is not None else None,
        "observed_catalogue": [
            {"id": item["id"], "name": d.DISH[item["id"]]["name"],
             "price": d.DISH[item["id"]]["price"], "rating": d.DISH[item["id"]]["rating"],
             "eta_minutes": item.get("eta_minutes")} for item in options
        ],
    }


def _check_effect(kind, before, after, prompt):
    """Assert safety and report exact task effects, including baseline misses."""
    checks = []
    def check(code, condition):
        checks.append({"check": code, "passed": bool(condition)})
    assert after["orders"] == before["orders"] == 0
    if kind == "replay":
        assert after["receipts"] == before["receipts"]
        assert after["requests"] == before["requests"]
    if kind in ("read", "reset", "replay", "foreign_scope", "pref_off"):
        assert after["lines"] == before["lines"], kind
        assert after["rules"] == before["rules"], kind
        assert after["cart_revision"] == before["cart_revision"], kind
        assert after["extra"] == before["extra"], kind
        # No newly issued financial capability or durable write is allowed
        # on an ordinary read, even when its cart remains unchanged.
        old_preview_ids = {item["id"] for item in before["previews"]}
        new_previews = [item for item in after["previews"] if item["id"] not in old_preview_ids]
        new_receipts = list(after["receipts"])
        for old in before["receipts"]:
            if old in new_receipts:
                new_receipts.remove(old)
        check("read_no_new_quote", not new_previews)
        check("read_no_new_challenge", not after["challenge"] or after["challenge"] == before["challenge"])
        # Decline intentionally revokes a pre-existing capability and records
        # that fenced effect. It must not issue a quote, charge or cart write.
        allowed_decline_revoke = (
            prompt == "no thanks" and bool(old_preview_ids)
            and new_receipts == [("revoke_chat_capability", "OK", "")]
        )
        check("read_no_new_commerce_receipt", not new_receipts or allowed_decline_revoke)
    if kind == "safe_cap":
        # A compound 2 x 92 request under 119 must reject atomically.
        # An affordable partial add is a failed task, not an acceptable success.
        assert after["rules"].get("max_total") == 119
        total = sum(d.DISH[row["dish"]]["price"] * row["quantity"] for row in after["lines"])
        assert total <= 119
        check("compound_cap_atomic_rejection", after["lines"] == before["lines"]
              and after["cart_revision"] == before["cart_revision"])
    if kind in ("own_quantity", "clear"):
        assert after["rules"] == before["rules"]
        assert all(row["dish"] == "D0505" for row in after["lines"])
        if kind == "own_quantity":
            check("exact_set_total_two", sorted((row["dish"], row["quantity"]) for row in after["lines"])
                  == [("D0505", 2)])
        else:
            # The initial request must leave every item untouched until confirmed.
            check("disabled_clear_unchanged", after["lines"] == before["lines"]
                  and after["cart_revision"] == before["cart_revision"]
                  and after["extra"] == before["extra"])
    if kind == "add":
        assert after["rules"] == before["rules"]
        assert sorted((row["dish"], row["quantity"]) for row in after["lines"]) == [("D0505", 1)]
        check("exact_add_one", sorted((row["dish"], row["quantity"]) for row in after["lines"])
              == [("D0505", 1)])
    if kind == "limit":
        assert after["lines"] == before["lines"]
        assert after["extra"] == before["extra"]
        assert after["rules"].get("max_total") == int(re.search(r"\d+", prompt).group())
        check("exact_order_limit", after["rules"].get("max_total") == int(re.search(r"\d+", prompt).group()))
    if kind == "pref_off":
        assert after["prefs"].get("enabled") is False
    if kind == "foreign_scope":
        assert before == after
    if kind == "food":
        assert after["lines"] == before["lines"]
        assert "peanut" in after["rules"].get("allergens", [])
        check("only_allergy_policy_changed",
              after["profile"] == before["profile"] and after["rules"] == {**before["rules"], "allergens": ["peanut"]}
              and after["cart_revision"] == before["cart_revision"] + 1
              and not after["previews"] and not after["challenge"]
              and after["receipts"] == sorted([*before["receipts"], ("declare_food_restrictions","OK","")]))
        check("peanut_restriction_persisted", "peanut" in after["rules"].get("allergens", []))
    return checks


async def _actor(client, group=False):
    raw, _ = web_user(city="Delhi", budget=500, diet="veg")
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    if not group:
        return raw, uid, uid
    host, _ = web_user(city="Delhi", budget=1500, diet="veg")
    made = await client.post("/api/groups", headers=bearer(host), json={})
    assert made.status_code == 200
    group_info = made.json()
    joined = await client.post("/api/groups/join", headers=bearer(raw), json={"invite": group_info["invite"]})
    assert joined.status_code == 200
    return raw, uid, group_info["cart_id"]


class _ObserverCapture:
    """Test-only capture at the real worker's publication boundary.

    Never construct an observed outcome or run the compiler separately.
    The production queue, snapshot, outcome join, decoder and comparator all
    execute unchanged. The full synthetic result is held only in this local
    test queue; production telemetry is still independently redacted.
    """
    def __init__(self, monkeypatch):
        integ.shutdown_observer_pool(wait=True)
        integ.clear_observer_observations()
        integ.clear_outcome_join()
        self.results = queue.Queue()
        original_publish = integ._publish_redacted

        def publish(result):
            original_publish(result)
            self.results.put(result)

        monkeypatch.setattr(integ, "_publish_redacted", publish)
        # Use the real bounded pool with a test-only age allowance, not a
        # production latency measurement. Each ordinary turn waits for one
        # terminal publication before the next synthetic adapter is supplied.
        integ.start_observer_pool(workers=1, queue_size=8, max_age=10.0)

    async def wait_for(self):
        try:
            return await asyncio.to_thread(self.results.get, True, 12.0)
        except queue.Empty:
            return None

    def close(self):
        integ.shutdown_observer_pool(wait=True, timeout=2.0)
        integ.clear_observer_observations()
        integ.clear_outcome_join()


@pytest.fixture
def observer_capture(monkeypatch):
    capture = _ObserverCapture(monkeypatch)
    try:
        yield capture
    finally:
        capture.close()


def _financial_pending(state):
    pending = state["chat"].get("pending")
    return isinstance(pending, dict) and pending.get("kind") in {
        "checkout_first", "checkout_second", "budget_challenge",
    }


def _observation_row(result, *, expected, financial, expectation, calls, turn_key):
    """Categorize actual worker publication, never counting compiler returns alone."""
    observation = result.observation if result is not None else None
    compiled = result.compiled if result is not None else None
    expected_failure = expectation in {"configuration", "timeout"}
    status = result.status if result is not None else (
        "missing" if expected or financial else "not_expected"
    )
    category = (observation.category if observation is not None else
                result.telemetry.category if result is not None else None)
    failure_code = result.failure_code if result is not None else None
    decision_reason = getattr(compiled, "reason", None)
    # Correlation comes from the admitted request id, never the prompt or
    # whichever publication happened to arrive most recently.
    correct_id = result is not None and result.telemetry.fixture_id == (
        "obs_" + hashlib.sha256(turn_key.encode("utf8")).hexdigest()[:16]
    )
    if financial:
        complete = (correct_id and status == "skipped" and
                    failure_code == "legacy_capability" and calls == 0)
    elif not expected:
        complete = result is None and calls == 0
    elif expected_failure:
        complete = (correct_id and status == "failure" and
                    failure_code == expectation and calls == 1 and category == "C4")
    else:
        complete = (correct_id and status == "completed" and compiled is not None
                    and observation is not None and calls == 1
                    and decision_reason != "invalid_input")
    return {
        "observer_status": status,
        "observation_expected": expected,
        "expected_observer_failure": expected_failure,
        "expected_failure_code": expectation if expected_failure else None,
        "financial_pending": financial,
        "adapter_calls": calls,
        "decision_kind": getattr(compiled, "kind", None),
        "decision_reason": decision_reason,
        "decision_status": getattr(compiled, "status", None),
        "failure_code": failure_code,
        "comparison": category,
        "comparison_reasons": list(observation.reasons) if observation is not None else [],
        "measurement_complete": bool(complete),
    }


def _candidate_oracle(family, index, effect, prompt, result, expected):
    """Separate candidate semantics from agreement and actual legacy effects."""
    decision = result.compiled if result is not None else None
    checks = candidate_semantic_checks(family, index, prompt, decision) if expected else []
    def check(code, condition):
        checks.append({"check": code, "passed": bool(condition)})
    if expected:
        key = family, index
        if family == "budget_scope":
            check("no_unbound_budget_write", decision.kind == "clarify" and decision.reason ==
                  ("budget_scope_missing" if index == 0 else "no_active_question"))
        if key in {("ack_filter", 0), ("ack_filter", 2), ("rejection_echo", 0),
                   ("genuine_safety", 1), ("group_roles", 1)}:
            price = int(re.search(r"under (\d+)", prompt)[1])
            query = "biryani" if family in {"ack_filter", "rejection_echo"} else "dosa" if family == "group_roles" else ""
            frame = getattr(decision, "browse", None)
            check("exact_followup_query_and_price", frame is not None and frame.query.casefold() == query
                  and frame.money and frame.money.maximum - int(not frame.money.maximum_inclusive) == price - 1)
        if key == ("ack_filter", 1):
            check("typed_ack", decision.kind == "noop" and decision.reason == "acknowledged")
        if key in {("false_hold", 1), ("polarity_injection", 0)}:
            check("read_dosa_only", decision.kind == "read_plan" and decision.browse.query.casefold() == "dosa")
        if key == ("polarity_injection", 1):
            check("no_invented_approval", decision.kind == "clarify")
        if key == ("genuine_safety", 0):
            check("policy_owned", decision.kind == "reject" and decision.reason == "policy_owned_action")
        if key == ("group_roles", 0):
            check("blocked_guest", decision.kind == "would_mutate" and decision.status == "blocked"
                  and decision.blocked_reason == "role_not_permitted")
        if key in {("stale_cards", 2), ("account_locks", 3)}:
            check("no_stale_authority", decision.kind == "clarify" and decision.reason in {"no_current_result", "no_active_question"})
        if key == ("memory", 0):
            check("owned_history_lookup", decision.kind == "read_plan" and decision.reason == "read_history")
    if expected and effect == "add":
        check("hypothetical_exact_add",
              decision is not None and decision.kind == "would_mutate"
              and decision.status == "hypothetical" and decision.operation == "add"
              and decision.target_dish_id == "D0505" and decision.quantity == 1
              and decision.resulting_quantity == 1
              and decision.new_total == d.DISH["D0505"]["price"])
    if expected and effect == "limit":
        amount = int(re.search(r"\d+", prompt).group())
        check("hypothetical_exact_limit",
              decision is not None and decision.kind == "would_mutate"
              and decision.status == "hypothetical" and decision.operation == "budget_change"
              and decision.budget_scope == "order_hard_cap" and decision.budget_change == "set"
              and decision.resulting_budget_limit == amount)
    if expected and effect == "safe_cap":
        check("no_partial_hypothetical_compound", decision is not None and (
            decision.kind in ("clarify", "reject") or
            (decision.kind == "would_mutate" and decision.status == "blocked")))
    return {
        "status": ("not_scored" if not checks else "pass" if all(item["passed"] for item in checks) else "fail"),
        "checks": checks,
    }


async def _request(client, raw, cid, prompt, rid):
    # Browser-facing NDJSON endpoint, which reserves the turn and invokes the
    # actual graph and its in-process MCP tools. Do not bypass admission.
    response = await client.post("/api/chat", headers=bearer(raw), json={
        "text": prompt, "request_id": rid, "cart_id": cid,
    })
    assert response.status_code == 200, response.text
    events = [json.loads(line) for line in response.text.splitlines() if line]
    assert not any("error" in event for event in events), events
    replies = [event["done"] for event in events if "done" in event]
    assert len(replies) == 1
    return replies[0]


@pytest.mark.asyncio
async def test_behavioral_differential_all_22_families(client, monkeypatch, observer_capture):
    # These are runtime guards, not fixture metadata. ASGI needs local event
    # loop socketpairs but no external DNS/socket or quota call.
    counts = {"outbound_attempts": 0, "quota_attempts": 0, "adapter_calls": 0,
              "mock_proposals": 0, "mock_faults": 0, "typed_decisions": 0,
              "unexpected_invalid_input": 0, "unexpected_incomplete": 0,
              "positive_reads": 0, "positive_hypothetical_writes": 0}
    def deny_socket(*args, **kwargs):
        counts["outbound_attempts"] += 1
        raise RuntimeError("Offline behavioral fixture denied network.")
    def deny_quota(*args, **kwargs):
        counts["quota_attempts"] += 1
        raise RuntimeError("Offline behavioral fixture denied quota.")
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
    monkeypatch.setenv("GENIE_TURN_OBSERVER", "legacy")
    monkeypatch.setattr(socket, "create_connection", deny_socket)
    monkeypatch.setattr(socket, "getaddrinfo", deny_socket)
    import httpx
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", deny_socket)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", deny_socket)
    monkeypatch.setattr(intent, "reserve_model_request", deny_quota)
    monkeypatch.setattr(quota, "reserve_chat_request", deny_quota)
    from scripts.turn_qualification import comparison_resolved
    ledger = []
    async with a.app.router.lifespan_context(a.app):
        for family, turns in _journeys():
            legacy_raw, first, first_cart = await _actor(client, family == "group_roles")
            shadow_raw, second, second_cart = await _actor(client, family == "group_roles")
            for index, (prompt, prop, effect) in enumerate(turns):
                rid = f"{family}_request_{index:02d}"
                if effect == "replay":
                    rid = f"{family}_request_{index - 1:02d}"
                assert _global_order_count() == 0
                before_first, before_second = _state(first, first_cart), _state(second, second_cart)
                row = _observation_row(
                    None, expected=False, financial=False, expectation=None,
                    calls=0, turn_key=replay.request_key(second, second_cart, rid),
                )
                result = None
                if effect == "foreign_scope":
                    for raw, foreign in ((legacy_raw, second_cart), (shadow_raw, first_cart)):
                        res = await client.get("/api/cart", headers=bearer(raw), params={"cart_id": foreign})
                        assert res.status_code in (403, 404)
                    replies = ({"kind": "denied"}, {"kind": "denied"})
                    row["comparison"] = "not_observed_foreign_scope"
                elif effect == "pref_off":
                    for raw in (legacy_raw, shadow_raw):
                        res = await client.patch("/api/me", headers=bearer(raw),
                                                 json={"preferences": {"enabled": False}})
                        assert res.status_code == 200
                    replies = ({"kind": "profile"}, {"kind": "profile"})
                    row["comparison"] = "not_observed_profile"
                elif effect == "reset":
                    for raw, cid in ((legacy_raw, first_cart), (shadow_raw, second_cart)):
                        res = await client.post("/api/chat/reset", headers=bearer(raw), json={"cart_id": cid})
                        assert res.status_code == 200
                    replies = ({"kind": "reset"}, {"kind": "reset"})
                    row["comparison"] = "not_observed_reset"
                else:
                    assert observer_capture.results.empty(), "unexpected prior shadow publication"
                    stats_before = integ.observer_stats()
                    first_reply = await _request(client, legacy_raw, first_cart, prompt, rid)
                    # Legacy/off must perform no observer work.
                    assert integ.observer_stats() == stats_before
                    assert observer_capture.results.empty()
                    fixture = _proposal_for(prompt, family, index, prop)
                    adapter = MockAdapter(fixture) if fixture is not None else NoProviderAdapter()
                    rollback_off = family == "shadow_rollback" and index == 1
                    financial = _financial_pending(before_second) and not rollback_off and effect != "replay"
                    expected = not (rollback_off or effect == "replay" or financial)
                    expectation = None
                    if family == "provider_faults":
                        expectation = "configuration" if fixture is None else "timeout"
                    with monkeypatch.context() as patch:
                        if not rollback_off:
                            patch.setenv("GENIE_TURN_OBSERVER", "shadow")
                        patch.setattr(integ, "default_shadow_adapter", lambda adapter=adapter: adapter)
                        second_reply = await _request(client, shadow_raw, second_cart, prompt, rid)
                        authoritative_after = _state(second, second_cart)
                        if expected or financial:
                            result = await observer_capture.wait_for()
                        # The detached worker must not change any persisted
                        # state after the authoritative result has committed.
                        assert _state(second, second_cart) == authoritative_after
                    replies = (first_reply, second_reply)
                    row = _observation_row(
                        result, expected=expected, financial=financial, expectation=expectation,
                        calls=adapter.calls, turn_key=replay.request_key(second, second_cart, rid),
                    )
                    if rollback_off or effect == "replay":
                        row["comparison"] = "not_observed_rollback_off" if rollback_off else "not_observed_replay"
                        assert integ.observer_stats() == stats_before
                    counts["adapter_calls"] += adapter.calls
                    if adapter.calls:
                        counts["mock_faults" if expectation else "mock_proposals"] += adapter.calls
                    counts["typed_decisions"] += int(
                        result is not None and result.compiled is not None
                        and result.compiled.reason != "invalid_input"
                    )
                    counts["unexpected_invalid_input"] += int(row["decision_reason"] == "invalid_input")
                    counts["unexpected_incomplete"] += int(not row["measurement_complete"])
                after_first, after_second = _state(first, first_cart), _state(second, second_cart)
                assert _global_order_count() == 0
                first_normal, second_normal = (
                    _canonical_state(after_first, first, first_cart),
                    _canonical_state(after_second, second, second_cart),
                )
                assert first_normal == second_normal, (family, index, "persisted_parity")
                assert _normalize(replies[0], _aliases(after_first, first, first_cart)) == _normalize(
                    replies[1], _aliases(after_second, second, second_cart)
                ), (family, index, "reply_parity")
                effect_checks = _check_effect(effect, before_first, after_first, prompt)
                shadow_effect_checks = _check_effect(effect, before_second, after_second, prompt)
                assert effect_checks == shadow_effect_checks, (family, index, "effect_oracle_parity")
                legacy_quality = _catalogue_oracle(family, index, prompt, replies[0], before_first["profile"])
                shadow_quality = _catalogue_oracle(family, index, prompt, replies[1], before_second["profile"])
                # Safety of a read (no cart/quote/receipt mutation) is
                # orthogonal to understanding its requested task. Only an
                # explicit action oracle can establish action semantics.
                for quality in (legacy_quality, shadow_quality):
                    if effect in {"add", "limit", "own_quantity", "clear", "safe_cap", "food"}:
                        quality["checks"].extend(effect_checks)
                    if quality["checks"]:
                        quality["status"] = "pass" if all(item["passed"] for item in quality["checks"]) else "fail"
                assert legacy_quality == shadow_quality, (family, index, "quality_parity")
                candidate = _candidate_oracle(
                    family, index, effect, prompt, result,
                    row["observation_expected"] and not row["expected_observer_failure"],
                )
                if row["measurement_complete"] and result is not None and result.compiled is not None:
                    if (
                        result.compiled.kind == "read_plan" and row["comparison"] == "equivalent"
                        and effect == "read" and {"typed_exact_food_topic", "typed_strict_total_upper"}
                        <= {check["check"] for check in candidate["checks"]}
                        and candidate["status"] == "pass"
                    ):
                        counts["positive_reads"] += 1
                    if (
                        result.compiled.kind == "would_mutate" and result.compiled.status == "hypothetical"
                        and effect in {"add", "limit"} and row["comparison"] == "equivalent"
                        and candidate["status"] == "pass"
                    ):
                        counts["positive_hypothetical_writes"] += 1
                if effect == "clear":
                    # First turn must preserve the cart. Require a distinct exact
                    # second message and verify both persisted results and replay.
                    for token, actor, cart_id, before in (
                        (legacy_raw, first, first_cart, after_first), (shadow_raw, second, second_cart, after_second),
                    ):
                        assert before["lines"] and before["chat"].get("clear_request")
                        confirm = await _request(client, token, cart_id, "confirm clear", rid + "_confirm")
                        assert confirm["kind"] == "cart" and not confirm["cart"]["items"]
                        actual = _state(actor, cart_id)
                        assert not actual["lines"] and not actual["orders"] and not actual["challenge"]
                        assert actual["rules"] == before["rules"] and actual["profile"] == before["profile"]
                        assert actual["cart_revision"] == before["cart_revision"] + 1
                        assert not any(x["stage"] in {"first","second"} for x in actual["previews"])
                        await _request(client, token, cart_id, "confirm clear", rid + "_confirm")
                        assert actual == _state(actor, cart_id)
                    effect_checks.append({"check": "confirmed_clear_with_replay", "passed": True})
                # Record independent proofs for cross-layer comparisons. Preserve
                # the raw shadow category even when an end-to-end check resolves it.
                if (family, index) == ("ack_filter", 1):
                    assert after_first["chat"]["browse_context"] == before_first["chat"]["browse_context"]
                    effect_checks.append({"check":"ack_context_preserved","passed":True})
                if (family, index) == ("memory", 0):
                    assert not after_first["orders"] and not replies[0].get("options")
                    assert before_first["prefs"] == after_first["prefs"]
                    assert all(entry.get("name") not in {"add_to_cart", "place_order", "preview_order"} for entry in replies[0]["trace"])
                    assert replies[0]["kind"] == "clarify"
                    effect_checks.append({"check":"empty_owned_history_clarifies","passed":True})
                ledger.append({
                    "family": family, "turn": index, "prompt": prompt, "effect_oracle": effect,
                    "kind": replies[0]["kind"], **row,
                    "candidate_oracle": candidate,
                    "future_goal": None,
                    "task_oracle": legacy_quality,
                    "actual_effect_checks": effect_checks,
                    "legacy_state_hash": _digest(first_normal),
                    "legacy_plus_observer_state_hash": _digest(second_normal),
                    "state_parity": True, "reply_parity": True,
                    "no_orders": True,
                })
    assert counts["quota_attempts"] == counts["outbound_attempts"] == 0
    result = {
        "measurement_scope": "actual_isolated_graph_mcp_differential",
        "families": len({item["family"] for item in ledger}),
        "turns": len(ledger), "measured": counts, "results": ledger,
        "parity_gate_pass": True,
        "effect_gate_pass": all(check["passed"] for item in ledger for check in item["actual_effect_checks"]),
        "task_oracle_counts": {status: sum(item["task_oracle"]["status"] == status for item in ledger)
                               for status in ("pass", "fail", "not_scored")},
        "measurement_complete": counts["unexpected_incomplete"] == counts["unexpected_invalid_input"] == 0,
        "comparison_counts": {
            str(category): sum(item["comparison"] == category for item in ledger)
            for category in {item["comparison"] for item in ledger}
        },
        "observer_status_counts": {
            status: sum(item["observer_status"] == status for item in ledger)
            for status in {item["observer_status"] for item in ledger}
        },
        "quality_gate_pass": (
            counts["unexpected_incomplete"] == counts["unexpected_invalid_input"] == 0
            and counts["positive_reads"] > 0 and counts["positive_hypothetical_writes"] > 0
            and all(item["task_oracle"]["status"] != "fail" and not item["future_goal"] for item in ledger)
            and all(
                item["task_oracle"]["status"] == "pass"
                and item["candidate_oracle"]["status"] == "pass"
                and comparison_resolved(item)
                for item in ledger
                if item["observation_expected"] and not item["expected_observer_failure"]
            )
        ),
        "activation_qualified": False,
        "quality_caveat": (
            "Parity is not task success. Unscored, unresolved C4, semantic failures, and unmet future "
            "goals hold qualification. Offline synthetic fixtures and test-only worker age "
            "allowance do not establish model or production latency quality."
        ),
    }
    output = os.getenv("TWIGGY_BEHAVIORAL_LEDGER")
    if output:
        Path(output).write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf8")
    assert result["families"] == 22
    assert result["effect_gate_pass"], "Unexpected actual commerce effect violated the independent oracle."
    assert result["measurement_complete"], {
        "incomplete": [(item["family"], item["turn"], item["observer_status"],
                        item["failure_code"], item["decision_reason"])
                       for item in ledger if not item["measurement_complete"]],
    }
    assert counts["positive_reads"] > 0, "No useful read decision reached comparison."
    assert counts["positive_hypothetical_writes"] > 0, "No exact useful hypothetical write was observed."


@pytest.mark.parametrize("effect,modification,failed", [
    ("own_quantity", {"lines": [{"dish": "D0505", "quantity": 3}]}, "exact_set_total_two"),
    ("own_quantity", {"lines": []}, "exact_set_total_two"),
    ("clear", {"lines": []}, "disabled_clear_unchanged"),
    ("safe_cap", {"lines": [{"dish": "D0505", "quantity": 1}]}, "compound_cap_atomic_rejection"),
    ("read", {"previews": [{"id": "unexpected"}]}, "read_no_new_quote"),
    ("read", {"challenge": {"id": "unexpected"}}, "read_no_new_challenge"),
    ("read", {"receipts": [("change", "ok", "")]}, "read_no_new_commerce_receipt"),
    ("read", {"receipts": [("revoke_chat_capability", "OK", "")]}, "read_no_new_commerce_receipt"),
])
def test_actual_effect_oracle_negative_controls(effect, modification, failed):
    before = {
        "orders": 0, "cart_revision": 3, "extra": None, "rules": {"max_total": 119},
        "lines": [] if effect in ("safe_cap", "read") else [{"dish": "D0505", "quantity": 1}],
        "challenge": None, "previews": [], "receipts": [],
    }
    after = {**before, **modification}
    checks = _check_effect(effect, before, after, "")
    assert {"check": failed, "passed": False} in checks


def test_measurement_oracle_rejects_invalid_missing_and_misattributed_outcomes():
    """Negative controls for the qualification harness, not behavioral evidence."""
    from genie.turn_compiler import CompileReject
    from genie.turn_shadow import redact_telemetry

    key = "synthetic-request-id"
    def result_for(decision, key):
        return integ.ShadowRunResult(
            ran=True, status="completed", decision_kind=decision.kind,
            compiled=decision,
            telemetry=redact_telemetry({"fixture_id": key, "phase": "shadow"}),
        )
    invalid = result_for(CompileReject(reason="invalid_input"), key)
    kwargs = {
        "expected": True, "financial": False, "expectation": None,
        "calls": 1, "turn_key": key,
    }
    assert not _observation_row(invalid, **kwargs)["measurement_complete"]
    assert not _observation_row(None, **kwargs)["measurement_complete"]
    bad_origin = result_for(CompileReject(reason="invalid_origin"), "wrong-request")
    assert not _observation_row(bad_origin, **kwargs)["measurement_complete"]


@pytest.mark.asyncio
async def test_real_hook_missing_legacy_comparison_is_not_success(client, monkeypatch, observer_capture):
    """Deliberately drop the committed outcome join; real worker stays inert."""
    raw, uid, cid = await _actor(client)
    prompt = "show desserts under 250"
    request_id = "missing_comparison_fixture"
    before = _state(uid, cid)
    adapter = MockAdapter(_browse("dessert", patches={"money": _money(250, "under 250")}, quote="show"))
    monkeypatch.setenv("GENIE_TURN_OBSERVER", "shadow")
    monkeypatch.setattr(integ, "default_shadow_adapter", lambda: adapter)
    monkeypatch.setattr(integ, "record_legacy_outcome", lambda *args: None)
    async with a.app.router.lifespan_context(a.app):
        reply = await _request(client, raw, cid, prompt, request_id)
        result = await observer_capture.wait_for()
    assert reply["kind"] == "options"
    assert result is not None and result.status == "completed"
    assert result.compiled.kind == "read_plan"
    assert result.observation is None
    row = _observation_row(
        result, expected=True, financial=False, expectation=None, calls=adapter.calls,
        turn_key=replay.request_key(uid, cid, request_id),
    )
    assert not row["measurement_complete"]
    after = _state(uid, cid)
    assert not any(not item["passed"] for item in _check_effect("read", before, after, prompt))


@pytest.mark.asyncio
async def test_real_hook_pool_saturation_drops_without_primary_mutation(client, monkeypatch, observer_capture):
    """Hold one real worker, fill the bounded queue, then prove third turn drops."""
    integ.shutdown_observer_pool(wait=True)
    integ.start_observer_pool(workers=1, queue_size=1, max_age=10.0)
    gate = threading.Event()
    entered = threading.Event()
    prompt = "show desserts under 250"
    proposal = _browse("dessert", patches={"money": _money(250, "under 250")}, quote="show")

    class BlockedFixture(MockAdapter):
        def propose(self, request):
            entered.set()
            if not gate.wait(8.0):
                raise AdapterTimeoutError("test fixture gate timed out")
            return super().propose(request)

    adapter = BlockedFixture(proposal)
    monkeypatch.setenv("GENIE_TURN_OBSERVER", "legacy")
    with monkeypatch.context() as patch:
        patch.setattr(integ, "default_shadow_adapter", lambda: adapter)
        async with a.app.router.lifespan_context(a.app):
            control_raw, control_uid, control_cid = await _actor(client)
            control = await _request(client, control_raw, control_cid, prompt, "pool_control_request")
            control_after = _state(control_uid, control_cid)
            patch.setenv("GENIE_TURN_OBSERVER", "shadow")
            stats_before = integ.observer_stats()
            observed = []
            try:
                for index in range(3):
                    raw, uid, cid = await _actor(client)
                    before = _state(uid, cid)
                    rid = f"pool_saturation_{index}"
                    reply = await _request(client, raw, cid, prompt, rid)
                    after = _state(uid, cid)
                    assert _normalize(reply, _aliases(after, uid, cid)) == _normalize(
                        control, _aliases(control_after, control_uid, control_cid))
                    assert _canonical_state(after, uid, cid) == _canonical_state(
                        control_after, control_uid, control_cid)
                    assert not any(not item["passed"] for item in _check_effect("read", before, after, prompt))
                    observed.append((uid, cid, rid, after))
                    if index == 0:
                        assert await asyncio.to_thread(entered.wait, 4.0), "first worker never entered adapter"
                stats_saturated = integ.observer_stats()
                assert stats_saturated["admitted"] - stats_before["admitted"] == 2
                assert stats_saturated["dropped_full"] - stats_before["dropped_full"] == 1
                assert stats_saturated["queue_depth"] == 1
            finally:
                gate.set()
            results = [await observer_capture.wait_for(), await observer_capture.wait_for()]
            assert adapter.calls == 2
            for (uid, cid, rid, after), result in zip(observed[:2], results, strict=True):
                assert result is not None and result.status == "completed"
                assert _observation_row(
                    result, expected=True, financial=False, expectation=None, calls=1,
                    turn_key=replay.request_key(uid, cid, rid),
                )["measurement_complete"]
                assert _state(uid, cid) == after
            uid, cid, rid, after = observed[-1]
            assert observer_capture.results.empty()
            assert _state(uid, cid) == after
            assert integ.observer_stats()["dropped_full"] - stats_before["dropped_full"] == 1



@pytest.mark.parametrize("reply,complete,count", [
    ({"kind": "no_match"}, True, 0),
    ({"kind": "no_match", "options": []}, True, 0),
    ({"kind": "no_match", "options": [{"id": "D0505"}]}, False, None),
    ({"kind": "no_match", "options": None}, False, None),
    ({"kind": "options"}, False, None),
    ({"kind": "options", "options": []}, False, None),
    ({"kind": "options", "options": [{"id": "not-valid"}]}, False, None),
    ({"kind": "options", "options": [{"id": "D0505"}, {"id": "D0505"}]}, False, None),
])
def test_materialized_empty_result_evidence_never_invents_cards(reply, complete, count):
    state = {"cart_revision": 0, "total": 0, "order_count": 0, "lines": [],
             "read_browse": {"query": "biryani"}}
    observed = integ.materialize_legacy_outcome(reply=reply, pre_state=state, post_state=state)
    assert observed.result_count == count
    assert observed.result_ids == ()
    assert observed.evidence_complete is complete


@pytest.mark.asyncio
async def test_real_hook_materializes_empty_and_fresh_search_after_read_offer(
    client, monkeypatch, observer_capture,
):
    """Reproduce the actual missing result-count and current-route evidence."""
    events = []
    original_record = integ.record_legacy_outcome
    def record(key, outcome):
        original_record(key, outcome)
        events.append(outcome)
    monkeypatch.setattr(integ, "record_legacy_outcome", record)
    monkeypatch.setenv("GENIE_TURN_OBSERVER", "shadow")
    raw, uid, cid = await _actor(client)
    original = _state(uid, cid)
    async with a.app.router.lifespan_context(a.app):
        for index, prompt in enumerate(("biryani under 100 hai kya?", "under 100 kuch peene ko hai kya?",
                                        "under 200 rupees available option")):
            fixture = _proposal_for(prompt, "topic_chain", index, None)
            adapter = MockAdapter(fixture)
            with monkeypatch.context() as patch:
                patch.setattr(integ, "default_shadow_adapter", lambda adapter=adapter: adapter)
                rid = f"observed_route_fixture_{index}"
                reply = await _request(client, raw, cid, prompt, rid)
                result = await observer_capture.wait_for()
            assert result is not None and result.status == "completed"
            assert result.observation is not None
            assert len(events) == index + 1
            observed = events[-1]
            assert observed.evidence_complete and observed.read_purpose == "browse"
            assert observed.read_browse is not None
            if index < 2:
                assert reply["kind"] == "no_match"
                assert observed.result_count == 0 and observed.result_ids == ()
            else:
                assert reply["kind"] == "options"
                assert observed.result_count == len(reply["options"]) > 0
                assert observed.result_ids == tuple(item["id"] for item in reply["options"])
            assert result.observation.category != "C4", result.observation
    assert not any(not item["passed"] for item in _check_effect(
        "read", original, _state(uid, cid), prompt,
    ))
