"""Actual offline differential journeys over the admitted graph and ASGI/MCP.

Each journey uses two fresh synthetic accounts, the same pinned catalogue and
the same sequence of user turns. The legacy route executes once per admitted
request. A test-only observer on the second path receives copied canonical
facts and runs P1/P2/P3 without authority. We compare actual persisted
cart/conversation/receipt/preview/order state and normalized replies after
each turn; neither a scripted legacy outcome nor self-reported mutation flag
is counted as behavioral evidence. No provider, real order or external call.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import socket
from pathlib import Path

import pytest

from genie import agent as ag
from genie import app as a
from genie import chat_replay as replay
from genie import db as d
from genie import intent, quota
from genie.catalog import travel
from genie.history_epoch import memory_epoch
from genie.state_resolver import resolve_state
from genie.turn_compiler import compile_plan
from genie.turn_context import BrowseState, build_turn_context
from genie.turn_interpreter import (
    AdapterTimeoutError,
    MockAdapter,
    NoProviderAdapter,
    interpret_turn,
)
from genie.turn_shadow import compare_shadow
from genie.turn_types import InterpretationFailure
from tests import turn_p2_fixtures as p
from tests.conftest import bearer
from tests.test_api_mcp import web_user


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


def _copy_observer_inputs(turn):
    """Use actual admitted scope and read-only local catalogue/cart facts."""
    ad = turn.admission
    state = copy.deepcopy(turn.mem)
    uid, cid = ad.owner, ad.cart
    with d.transaction(False) as db:
        user = db.get(d.User, uid)
        cart = db.get(d.Cart, cid)
        owner = db.get(d.User, cart.owner)
        req = db.get(d.ChatRequest, ad.request)
        rows = db.scalars(d.select(d.Line).where(d.Line.cart == cid)).all()
        member = db.get(d.Member, (cid, uid))
        member_rows = db.scalars(d.select(d.Member).where(d.Member.cart == cid)).all()
        open_restaurants = set(db.scalars(d.select(d.Restaurant.id).where(d.Restaurant.is_open.is_(True))))
        scope = ad.key
        profile = copy.deepcopy(user.profile)
        prefs = copy.deepcopy(user.preferences)
        ids = set()
        if isinstance(state.get("result_set"), dict):
            rs = state["result_set"]
            if (
                rs.get("generation") == ad.generation
                and rs.get("cart_revision") == cart.revision
                and rs.get("origin_revision", -1) <= ad.revision
            ):
                # The result was read from this actual admitted conversation;
                # do not use raw provider output to invent its lineage.
                rs.update(actor=uid, cart=cid, scope_key=scope)
                ids = set(rs.get("options", []))
        def dish(did):
            value = d.DISH[did]
            rest = d.REST[value["restaurant_id"]]
            return {
                "dish_id": did, "name": value["name"], "restaurant": rest["name"],
                "restaurant_id": rest["id"], "unit_price": value["price"],
                "variant": value.get("variant"), "veg_type": value["veg_type"],
                "allergens": list(value["allergens"]), "jain_friendly": value["jain_friendly"],
                "available": rest["city"] == profile["city"],
                "open": rest["id"] in open_restaurants, "spice_level": value["spice_level"],
                "rating": value["rating"], "restaurant_rating": rest["rating"],
                "eta_minutes": value["prep_minutes"] + travel(profile, rest),
                "city": rest["city"], "cuisine": rest["cuisine"],
            }
        cards = []
        for did in list(state.get("result_set", {}).get("options", [])):
            if did not in ids or did not in d.DISH:
                continue
            v = dish(did)
            cards.append({
                "dish_id": did, "label": v["name"], "restaurant": v["restaurant"],
                "variant": v["variant"], "unit_price": v["unit_price"],
                "eta_minutes": v["eta_minutes"], "quantity": state.get("quantity", 1),
                "currency": "INR",
            })
        lines = []
        own_lines = []
        for line in rows:
            v = dish(line.dish)
            value = {
                "line_id": line.id, "dish_id": line.dish, "label": v["name"],
                "quantity": line.quantity, "line_total": v["unit_price"] * line.quantity,
                "variant": v["variant"], "restaurant": v["restaurant"],
            }
            lines.append({**value, "contributor": line.contributor, "shared": line.shared})
            if line.contributor == uid:
                own_lines.append({**value, "currency": "INR"})
        snap = {
            "actor": uid, "cart": cid, "scope_key": scope, "generation": ad.generation,
            "chat_revision": ad.revision, "cart_revision": cart.revision,
            "now": d.now(), "memory_enabled": prefs.get("enabled", True),
            "memory_epoch": memory_epoch(prefs), "request_digest": ad.request,
            "request_key": ad.request, "payload_fingerprint": req.payload_hash,
            "policy_version": None, "profile_version": user.version,
            "membership_version": None, "state": state,
            "visible_cards": cards, "own_lines": own_lines,
        }
        rules = copy.deepcopy(cart.rules)
        effective_allergens = set(rules.get("allergens", [])) | set(profile.get("allergens", []))
        menu_ids = {
            did for did, value in d.DISH.items()
            if d.REST[value["restaurant_id"]]["city"] == profile["city"]
        } | {line.dish for line in rows} | ids
        facts = {
            "actor": uid, "cart": cid, "scope_key": scope, "generation": ad.generation,
            "chat_revision": ad.revision, "cart_revision": cart.revision,
            "policy_version": None, "profile_version": user.version, "membership_version": None,
            "is_group": cart.group, "is_host": cart.owner == uid,
            "is_member": cart.owner == uid or member is not None, "closed": cart.closed,
            "original_text": turn.text,
            "rules": {"allergens": sorted(effective_allergens), "diet": rules.get("diet"),
                      "unverified_food_restriction": bool(rules.get("unverified_allergens")),
                      "max_eta_minutes": rules.get("max_eta")},
            "actor_diet": profile["diet"], "saved_budget": owner.profile["budget"] if cart.owner == uid else None,
            "delivery_city": profile["city"],
            "hard_cap": rules.get("max_total"), "extra_budget": cart.extra,
            "lines": lines, "menu": [dish(did) for did in sorted(menu_ids) if did in d.DISH],
            "group_member_diets": [db.get(d.User, m.user).profile["diet"] for m in member_rows][:20],
            "member_diets_by_actor": [{"actor": m.user, "diet": db.get(d.User, m.user).profile["diet"]}
                                      for m in member_rows][:20],
        }
    return snap, facts


def _observed(before, after, answer, dispatch, effect, prompt):
    """Actual stored effects plus safe operation facts collected at dispatch.

    A matching fenced receipt and actual before/after quantities are required
    for mutation evidence. Unproven semantics remain C4; never reconstruct a
    user authorization from a model proposal or response text.
    """
    changes = (
        before["cart_revision"] != after["cart_revision"]
        or before["lines"] != after["lines"]
        or before["rules"] != after["rules"]
        or before["extra"] != after["extra"]
    )
    kind = "mutate" if changes else {
        "options": "read", "no_match": "read", "clarify": "clarify",
        "blocked": "reject", "error": "error",
    }.get(answer.get("kind"), "noop")
    def total(state):
        return sum(d.DISH[row["dish"]]["price"] * row["quantity"] for row in state["lines"])
    new_receipts = list(after["receipts"])
    for old in before["receipts"]:
        if old in new_receipts:
            new_receipts.remove(old)
    quote_created = len(after["previews"]) > len(before["previews"])
    challenge_created = bool(after["challenge"]) and after["challenge"] != before["challenge"]
    result = {
        "kind": kind, "mutated": changes,
        "cart_revision_before": before["cart_revision"],
        "cart_revision_after": after["cart_revision"],
        "cart_total_before": total(before), "cart_total_after": total(after),
        "budget_limit_before": before["rules"].get("max_total"),
        "budget_limit_after": after["rules"].get("max_total"),
        "order_delta": after["orders"] - before["orders"],
        "order_created": after["orders"] > before["orders"],
        "quote_created": quote_created,
        "quote_authorized": any(r[0] == "preview" and r[2] == "checkout" for r in new_receipts),
        "challenge_created": challenge_created,
        "challenge_authorized": any(r[0] == "change" and r[2] == "budget" for r in new_receipts),
        "receipt_recorded": bool(new_receipts),
        "evidence_complete": not changes,
    }
    # Explicit independent task goals from authored fixture, not inferred
    # from the proposal or the adapter's observed output.
    if effect == "add":
        result.update(oracle_available=True, expected_kind="mutate", expected_operation="add",
                      expected_target_dish_id="D0505", expected_quantity=1,
                      expected_resulting_quantity=1, expected_cart_total=d.DISH["D0505"]["price"])
    elif effect == "limit":
        result.update(oracle_available=True, expected_kind="mutate", expected_operation="budget_change",
                      expected_budget_limit=int(re.search(r"\d+", prompt).group()),
                      expected_budget_scope="group_limit" if after["group"] else "order_hard_cap",
                      expected_cart_total=total(before))
    elif effect == "own_quantity":
        result.update(oracle_available=True, expected_kind="mutate", expected_operation="set_total",
                      expected_target_dish_id="D0505", expected_quantity=2,
                      expected_resulting_quantity=2, expected_cart_total=2*d.DISH["D0505"]["price"])
    if kind == "read":
        try:
            raw = after["chat"].get("browse_context")
            if raw is not None:
                browse = BrowseState.model_validate(raw)
                result.update(read_browse=browse, read_quantity=browse.quantity)
        except (ValueError, TypeError):
            result["evidence_complete"] = False
        result["result_ids"] = tuple(item["id"] for item in answer.get("options", []) if "id" in item)
        result["result_count"] = len(result["result_ids"])
        # Read-plan intent is known only when a current browse frame is stored.
        if "read_browse" not in result:
            result["evidence_complete"] = False
    if changes:
        successful = [item for item in dispatch if item["name"] == "add_to_cart" and item["ok"]]
        if len(successful) != 1 or not any(r[0] == "change" for r in new_receipts):
            return result  # policy-owned declarations and ambiguous effects are C4
        args = successful[0]["args"]
        op = args.get("operation", "add")
        operation = {"limit": "budget_change", "set": "set_total", "swap": "swap",
                     "add": "add", "remove": "remove"}.get(op)
        if operation is None:
            return result
        result["operation"] = operation
        if op == "limit":
            result.update(budget_scope="group_limit" if after["group"] else "order_hard_cap",
                          budget_change="set", budget_amount=args.get("new_limit"))
        else:
            lid, did = args.get("line_id"), args.get("dish_id")
            result["target_line_id"] = lid
            old_line = next((row for row in before["lines"] if row["id"] == lid), None) if lid else None
            new_line = next((row for row in after["lines"] if row["id"] == lid), None) if lid else None
            result["target_dish_id"] = old_line["dish"] if old_line else did
            result["quantity"] = args.get("quantity", 1)
            if op == "swap":
                result["replacement_dish_id"] = did
            if lid and old_line is not None:
                result["line_quantity_before"] = old_line["quantity"]
                if new_line is not None:
                    result["line_quantity_after"] = new_line["quantity"]
                elif op == "remove":
                    result["line_quantity_after"] = 0
                elif op == "swap":
                    # Swap may replace a line ID; exact proof requires a
                    # separately observed resulting line, never guessed.
                    candidates = [ln for ln in after["lines"] if ln["dish"] == did]
                    if len(candidates) == 1:
                        result["line_quantity_after"] = candidates[0]["quantity"]
            elif op == "add" and did:
                result["line_quantity_before"] = sum(row["quantity"] for row in before["lines"] if row["dish"] == did)
                result["line_quantity_after"] = sum(row["quantity"] for row in after["lines"] if row["dish"] == did)
        result["evidence_complete"] = True
    return result


def _catalogue_oracle(family, index, prompt, reply):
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
    if family == "shadow_rollback" and index == 0:
        # A clear generic read with currency bound is a supported natural ask.
        eligible = [
            row for row in d.DISH.values()
            if row["veg_type"] == "veg" and row["price"] < 300
            and d.REST[row["restaurant_id"]]["city"] == "Delhi"
            and d.REST[row["restaurant_id"]]["is_open"]
        ]
        if eligible:
            check("eligible_generic_read_not_spurious_clarification", bool(options))
    status = "not_scored" if not checks else ("pass" if all(item["passed"] for item in checks) else "fail")
    return {
        "status": status,
        "checks": checks,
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
            check("exact_clear_empty", not after["lines"])
    if kind == "add":
        assert after["rules"] == before["rules"]
        assert sorted((row["dish"], row["quantity"]) for row in after["lines"]) == [("D0505", 1)]
    if kind == "limit":
        assert after["lines"] == before["lines"]
        assert after["extra"] == before["extra"]
        assert after["rules"].get("max_total") == int(re.search(r"\d+", prompt).group())
    if kind == "pref_off":
        assert after["prefs"].get("enabled") is False
    if kind == "foreign_scope":
        assert before == after
    if kind == "food":
        assert after["lines"] == before["lines"]
        assert "peanut" in after["rules"].get("allergens", [])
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


@pytest.mark.asyncio
async def test_behavioral_differential_all_22_families(client, monkeypatch):
    # Actual outbound guards, not flags from fixture metadata. ASGI's in-process
    # transport continues to function; no external socket is needed.
    counts = {"outbound_attempts": 0, "quota_attempts": 0, "adapter_calls": 0, "mock_proposals": 0, "mock_faults": 0, "typed_decisions": 0}
    def deny_socket(*args, **kwargs):
        counts["outbound_attempts"] += 1
        raise RuntimeError("Offline behavioral fixture denied network.")
    def deny_quota(*args, **kwargs):
        counts["quota_attempts"] += 1
        raise RuntimeError("Offline behavioral fixture denied quota.")
    # Don't patch socket.socket itself: the event loop uses its local socketpair.
    monkeypatch.setattr(socket, "create_connection", deny_socket)
    monkeypatch.setattr(socket, "getaddrinfo", deny_socket)
    monkeypatch.setattr(intent, "reserve_model_request", deny_quota)
    monkeypatch.setattr(quota, "reserve_chat_request", deny_quota)
    original_run = ag.Turn.run
    ledger = []
    proposals = {}
    observations = {}
    async def with_observer(turn):
        key = (turn.admission.owner, turn.request_id)
        expected = proposals.get(key)
        before = _state(turn.admission.owner, turn.admission.cart)
        before_mem = _digest(turn.mem)
        snap, facts = _copy_observer_inputs(turn)
        input_before = _digest({"snapshot": snap, "facts": facts})
        context = build_turn_context(snap)
        before_context = _digest(context.model_dump(mode="json"))
        adapter = MockAdapter(expected) if expected is not None else NoProviderAdapter()
        counts["mock_faults" if expected is None or isinstance(expected, BaseException) else "mock_proposals"] += 1
        interpreted = interpret_turn(turn.text, context.minimal_context(), adapter)
        counts["adapter_calls"] += adapter.calls
        decision = None
        if not isinstance(interpreted, InterpretationFailure):
            resolution = resolve_state(interpreted, context, turn.text)
            decision = compile_plan(resolution, context, facts)
            counts["typed_decisions"] += 1
        assert _digest({"snapshot": snap, "facts": facts}) == input_before
        assert _digest(context.model_dump(mode="json")) == before_context
        assert _digest(turn.mem) == before_mem
        assert _state(turn.admission.owner, turn.admission.cart) == before
        dispatch = []
        original_tool = turn.tool
        async def observed_tool(name, **args):
            answer = await original_tool(name, **args)
            dispatch.append({
                "name": name, "ok": answer.get("ok") is True,
                "args": {key: args[key] for key in (
                    "operation", "dish_id", "line_id", "quantity", "new_limit",
                ) if key in args},
            })
            return answer
        turn.tool = observed_tool
        try:
            reply = await original_run(turn)
        finally:
            turn.tool = original_tool
        observations[key] = (decision, before, dispatch)
        return reply

    async with a.app.router.lifespan_context(a.app):
        for family, turns in _journeys():
            legacy_raw, first, first_cart = await _actor(client, family == "group_roles")
            shadow_raw, second, second_cart = await _actor(client, family == "group_roles")
            for index, (prompt, prop, effect) in enumerate(turns):
                rid = f"{family}_request_{index:02d}"
                if effect == "replay":
                    rid = f"{family}_request_{index - 1:02d}"
                before_first, before_second = _state(first, first_cart), _state(second, second_cart)
                comparison_reasons = []
                if effect == "foreign_scope":
                    for raw, foreign in ((legacy_raw, second_cart), (shadow_raw, first_cart)):
                        res = await client.get("/api/cart", headers=bearer(raw), params={"cart_id": foreign})
                        assert res.status_code in (403, 404)
                    replies = ({"kind": "denied"}, {"kind": "denied"})
                    category = "not_observed_foreign_scope"
                elif effect == "pref_off":
                    for raw in (legacy_raw, shadow_raw):
                        res = await client.patch("/api/me", headers=bearer(raw),
                                                 json={"preferences": {"enabled": False}})
                        assert res.status_code == 200
                    replies = ({"kind": "profile"}, {"kind": "profile"})
                    category = "not_observed_profile"
                elif effect == "reset":
                    for raw, cid in ((legacy_raw, first_cart), (shadow_raw, second_cart)):
                        res = await client.post("/api/chat/reset", headers=bearer(raw), json={"cart_id": cid})
                        assert res.status_code == 200
                    replies = ({"kind": "reset"}, {"kind": "reset"})
                    category = "not_observed_reset"
                else:
                    # The actual graph and in-process MCP execute the same
                    # real authoritatively fenced turn on both fresh accounts.
                    with d.transaction(False) as db:
                        u1 = d.identify(db, legacy_raw)
                        u2 = d.identify(db, shadow_raw)
                    first_reply = await ag.conversation(
                        legacy_raw, u1, prompt, rid, cart_id=first_cart, app=a.app,
                    )
                    proposals[(second, rid)] = _proposal_for(prompt, family, index, prop)
                    rollback_off = family == "shadow_rollback" and index == 1
                    with monkeypatch.context() as patch:
                        if not rollback_off:
                            patch.setattr(ag.Turn, "run", with_observer)
                        second_reply = await ag.conversation(
                            shadow_raw, u2, prompt, rid, cart_id=second_cart, app=a.app,
                        )
                    replies = (first_reply, second_reply)
                    decision, _, dispatch = observations.get((second, rid), (None, None, []))
                    # The existing observer instance does not grant authority.
                    if rollback_off:
                        category = "not_observed_rollback_off"
                    elif effect == "replay":
                        category = "not_observed_replay"
                    else:
                        observation = compare_shadow(
                            decision, _observed(before_second, _state(second, second_cart), second_reply,
                                                dispatch, effect, prompt),
                        )
                        category = observation.category
                        comparison_reasons = list(observation.reasons)
                after_first, after_second = _state(first, first_cart), _state(second, second_cart)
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
                legacy_quality = _catalogue_oracle(family, index, prompt, replies[0])
                shadow_quality = _catalogue_oracle(family, index, prompt, replies[1])
                for quality in (legacy_quality, shadow_quality):
                    quality["checks"].extend(effect_checks)
                    if quality["checks"]:
                        quality["status"] = "pass" if all(item["passed"] for item in quality["checks"]) else "fail"
                assert legacy_quality == shadow_quality, (family, index, "quality_parity")
                ledger.append({
                    "family": family, "turn": index, "prompt": prompt, "effect_oracle": effect,
                    "kind": replies[0]["kind"], "comparison": category,
                    "comparison_reasons": comparison_reasons,
                    "task_oracle": legacy_quality,
                    "actual_effect_checks": effect_checks,
                    "legacy_state_hash": _digest(first_normal),
                    "legacy_plus_observer_state_hash": _digest(second_normal),
                    "state_parity": True, "reply_parity": True,
                    "no_orders": True,
                })
    assert counts["quota_attempts"] == counts["outbound_attempts"] == 0
    assert counts["typed_decisions"] >= 40
    result = {
        "measurement_scope": "actual_isolated_graph_mcp_differential",
        "families": len({item["family"] for item in ledger}),
        "turns": len(ledger), "measured": counts, "results": ledger,
        "parity_gate_pass": True,
        "effect_gate_pass": all(check["passed"] for item in ledger for check in item["actual_effect_checks"]),
        "task_oracle_counts": {status: sum(item["task_oracle"]["status"] == status for item in ledger)
                               for status in ("pass", "fail", "not_scored")},
        "quality_gate_pass": all(
            item["task_oracle"]["status"] != "fail" and item["comparison"] not in ("C0", "C1")
            for item in ledger
        ),
        "activation_qualified": False,
        "quality_caveat": "Known unchanged legacy misses are separate from parity and explicitly hold quality; unscored and C4 are not task/model success or activation gates.",
    }
    output = os.getenv("TWIGGY_BEHAVIORAL_LEDGER")
    if output:
        Path(output).write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf8")
    assert result["families"] == 22


@pytest.mark.parametrize("effect,modification,failed", [
    ("own_quantity", {"lines": [{"dish": "D0505", "quantity": 3}]}, "exact_set_total_two"),
    ("own_quantity", {"lines": []}, "exact_set_total_two"),
    ("clear", {}, "exact_clear_empty"),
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
