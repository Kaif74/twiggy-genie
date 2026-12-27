"""Owner-scoped, database-backed chat idempotency and execution fencing.

The cart row serializes scope admission, reset, each side effect and completion;
the conversation/request rows are locked beneath it. No reservation transaction
spans a model call. Every side effect is fenced and its receipt commits in the
same transaction. Failed/interrupted requests never execute again, even if
their final streamed answer was lost. The client must reconcile current state.
"""

import json
import os
import re
from contextvars import ContextVar
from dataclasses import dataclass

from sqlalchemy import func, select, update

from . import commerce as co
from . import db as d
from .catalog import catalogue
from .history_epoch import CAPABILITY_EPOCH, memory_epoch, memory_epoch_matches
from .pending import (
    PENDING_TTL,
    BudgetQuestion,
    CardChoiceQuestion,
    CheckoutFirst,
    CheckoutSecond,
    ReplacementQuestion,
    budget_capability_current,
    checkout_capability_current,
    load_pending,
    revoke_capability_digest,
    revoke_chat_capability,
)

LEASE_SECONDS = 90
REPLY_SECONDS = 86400
# Internal HTTP transport conveys only a random, scoped per-turn capability,
# never the user-provided client request ID as a write authorization.
HEADER = "X-Twiggy-Chat-Lease"
lease_header = ContextVar("chat_lease_header", default="")


@dataclass(frozen=True)
class Admission:
    owner: str
    cart: str
    key: str
    request: str
    revision: int
    generation: int
    lease: str
    memory: dict
    view_id: str | None = None
    selection: dict | None = None
    cart_revision: int = 0
    payload_fingerprint: str = ""
    memory_enabled: bool = False
    memory_epoch: int | None = None
    profile_version: int | None = None
    # In-memory shadow-only observation envelope; never persisted or used by commerce.
    shadow: dict | None = None
    active: dict | None = None
    # Exact, recent previous cart line displayed in this visible chat.
    previous_cart_line: tuple[str, str, int] | None = None


def hash_object(value):
    return d.digest(json.dumps(value, sort_keys=True, separators=(",", ":")))


def request_key(actor, cid, request_id):
    return hash_object([actor, cid, request_id])


def scope_key(actor, cid, view_id=None):
    # Preserve the existing personal-chat key while canonicalizing explicit
    # personal ID and absent ID. Scope authorization precedes every lookup.
    if view_id is not None:
        return hash_object(["visible-chat", actor, cid, view_id])
    return d.digest(actor + "|" + str(None if cid == actor else cid))


def locked_scope(db, user, cart_id):
    if cart_id == "":
        raise d.Problem("INVALID", "Specify a valid cart.", 422)
    return co.locked(db, user, cart_id)


def require_token(db, raw, owner):
    # Serialize a chat's authenticated side effect against logout/revocation.
    # This runs after locking the cart, not before it. Ordinary external MCP
    # and REST requests retain their existing authentication contract.
    token = db.scalar(
        select(d.Token).where(d.Token.id == d.digest(raw or ""))
        .with_for_update().execution_options(populate_existing=True)
    )
    if not token or token.owner != owner or token.expires <= d.now():
        raise d.Problem("UNAUTHORIZED", "Sign in again.", 401)


def recovery(db, record):
    committed = db.scalar(
        select(func.count()).select_from(d.ChatActionReceipt).where(
            d.ChatActionReceipt.request == record.id
        )
    )
    return d.Problem(
        "CHAT_RECOVERY_REQUIRED",
        "This request did not finish. Check your cart or orders before sending a new action.",
        actions_recorded=committed,
    )


def discard_visible_reply(db, chat):
    if chat.last_id:
        previous = db.get(d.ChatRequest, chat.last_id)
        if previous and previous.chat_scope == chat.id:
            previous.reply = None
            previous.reply_expires = None
    chat.last_id = None


def revoke_issued(db, chat, cart, record, retain=None):
    """Dispose of only capabilities issued by this cart/actor/generation.

    The caller owns the cart lock and the matching active/last request of
    this view. Receipt association survives a graph exception or dead process
    before pending memory is written. It never grants redemption authority.
    """
    if not record or (
        record.owner != chat.owner or record.cart != cart.id or record.chat_scope != chat.id
        or record.generation != chat.generation or record.revision > chat.revision
        or record.id not in (chat.active_request, chat.last_id)
    ):
        return
    for kind, digest in db.execute(select(
        d.ChatActionReceipt.capability_kind, d.ChatActionReceipt.capability_hash,
    ).where(d.ChatActionReceipt.request == record.id, d.ChatActionReceipt.capability_hash.is_not(None))):
        if (kind, digest) != retain:
            revoke_capability_digest(db, record.owner, cart, kind, digest)


def retained_capability(db, record, cart, memory, reply):
    """Only a validated, actually presented typed question can retain a token."""
    question = load_pending(memory.get("pending"), record.owner, cart.id)
    if not question or question.expires_at <= d.now():
        return None
    kind = reply.get("kind")
    if ((kind == "preview" and isinstance(question, CheckoutFirst))
        or (kind == "second" and isinstance(question, CheckoutSecond))) and checkout_capability_current(db, question, chat_scope=record.chat_scope):
        return "checkout", d.digest(question.confirmation_id)
    if kind == "budget" and isinstance(question, BudgetQuestion) and budget_capability_current(db, question, chat_scope=record.chat_scope):
        return "budget", d.digest(question.args.budget_approval)
    return None


def retired_ids(raw):
    if not isinstance(raw, list):
        return []
    return list(dict.fromkeys(
        value for value in raw[-100:]
        if isinstance(value, str) and re.fullmatch(r"D\d{4}", value)
    ))


def retired_contextual_dish(actor, cart, dish_ids):
    """A same-actor/cart denial-only check for unresolved contextual choices.

    Never read another actor's views, resurrect an option, return its identity,
    or grant authority. Fresh explicit Add and validated current questions use
    their own routes. A very large history fails closed for bare context only.
    """
    identities = set(retired_ids(list(dish_ids)))
    if not identities:
        return False
    with d.transaction(False) as db:
        tombstones = list(db.execute(select(
            d.Chat.state["retired_card_choice_ids"],
            d.Chat.state["retired_swap_ids"],
        ).where(
            d.Chat.owner == actor,
            select(d.ChatRequest.id).where(
                d.ChatRequest.owner == actor, d.ChatRequest.cart == cart,
                d.ChatRequest.chat_scope == d.Chat.id,
            ).exists(),
        ).limit(101)))
    if len(tombstones) > 100:
        return True
    return any(
        identities.intersection(retired_ids(card_ids) + retired_ids(swap_ids))
        for card_ids, swap_ids in tombstones
    )


def abandon(db, chat, cart):
    # Reset, lease expiry and failed completion are housekeeping for the
    # exact durable chat scope. Its already-locked cart grants no authority
    # over other views' newer quotes or independently issued capabilities.
    actor = db.get(d.User, chat.owner)
    if actor:
        revoke_chat_capability(db, actor, cart.id, chat.state.get("pending"), cart=cart, chat_scope=chat.id)
    # An interrupted graph may have created a quote/challenge before it
    # had the chance to save typed pending memory. Also consult the durable
    # receipts, including the last completed request if reset is explicit.
    if chat.last_id and chat.last_id != chat.active_request:
        revoke_issued(db, chat, cart, db.get(d.ChatRequest, chat.last_id))
    if chat.active_request:
        record = db.get(d.ChatRequest, chat.active_request)
        revoke_issued(db, chat, cart, record)
        if record and record.status == "running" and (
            record.chat_scope in (None, chat.id) and record.owner == chat.owner and record.cart == cart.id
            and record.generation == chat.generation and record.revision == chat.revision
        ):
            record.status = "interrupted"
            record.lease = None
    chat.active_request = None
    chat.busy = 0
    # The uncommitted graph may have consumed pending approvals or changed
    # the cart. Discard old transient authority; durable cart policy survives.
    # These are denial-only bounded identifiers, not revived result or write
    # authority. Keep both question types' tombstones across a view reset.
    retired_cards = retired_ids(chat.state.get("retired_card_choice_ids"))
    retired_swaps = retired_ids(chat.state.get("retired_swap_ids"))
    pending = load_pending(chat.state.get("pending"), chat.owner, cart.id)
    if isinstance(pending, CardChoiceQuestion) and pending.view_scope_hash == chat.id:
        retired_cards = list(dict.fromkeys(retired_cards + list(pending.proof.options)))[-100:]
    if isinstance(pending, ReplacementQuestion):
        retired_swaps = list(dict.fromkeys(retired_swaps + pending.candidates + [line.dish_id for line in pending.lines]))[-100:]
    chat.state = {}
    if retired_cards:
        chat.state["retired_card_choice_ids"] = retired_cards
    if retired_swaps:
        chat.state["retired_swap_ids"] = retired_swaps
    if retired_cards or retired_swaps:
        chat.state["retired_dish_ids"] = list(dict.fromkeys(retired_cards + retired_swaps))[-100:]
    discard_visible_reply(db, chat)
    chat.reply = {}


def cached(db, chat, record, c):
    if record.chat_scope != chat.id or record.generation != chat.generation or record.status == "expired":
        raise d.Problem("CHAT_STALE", "This request belongs to an earlier chat. Review current state.")
    if record.status == "rejected":
        if record.reply and record.reply_expires and record.reply_expires > d.now():
            raise d.Problem(record.reply["code"], record.reply["message"], record.reply["status"])
        raise d.Problem("CHAT_STALE", "This rejected request has expired. Ask for fresh suggestions.")
    if record.status == "running":
        if chat.active_request == record.id and chat.busy > d.now():
            raise d.Problem("BUSY", "Finish the previous message first.")
        raise recovery(db, record)
    if record.status != "done":
        raise recovery(db, record)
    if not record.reply_expires or record.reply_expires <= d.now() or record.reply is None:
        raise d.Problem("CHAT_STALE", "This request's saved reply has expired. Review current state.")
    # A completed old request must not re-execute or revive hidden choices,
    # declines, or quotes. If newer state exists, require fresh reconciliation
    # rather than delivering obsolete cards into a current conversation.
    if record.revision != chat.revision or record.cart_revision != c.revision:
        raise d.Problem("CHAT_STALE", "A newer message or cart update exists. Review current state.")
    epoch = chat.state.get("reply_personalization_epoch")
    if epoch is not None:
        preferences = db.scalar(select(d.User.preferences).where(d.User.id == record.owner))
        if not memory_epoch_matches(preferences, epoch):
            raise d.Problem("CHAT_STALE", "Preference memory changed. Ask for fresh options.")
    kind = record.reply.get("kind")
    pending = load_pending(chat.state.get("pending"), record.owner, c.id)
    if kind in ("preview", "second"):
        expected = CheckoutFirst if kind == "preview" else CheckoutSecond
        if not isinstance(pending, expected) or pending.expires_at <= d.now() or not checkout_capability_current(db, pending, chat_scope=record.chat_scope):
            raise d.Problem("CHAT_STALE", "This preview is no longer current. Review your cart.")
    if kind == "options" and record.reply.get("result_set"):
        shown = chat.state.get("result_set") or {}
        if shown.get("id") != record.reply["result_set"]["id"] or shown.get("expires", 0) <= d.now():
            raise d.Problem("CHAT_STALE", "These options have expired. Ask for fresh suggestions.")
    if kind == "budget" and (
        not isinstance(pending, BudgetQuestion) or pending.expires_at <= d.now()
        or not budget_capability_current(db, pending, chat_scope=record.chat_scope)
    ):
        raise d.Problem("CHAT_STALE", "This budget offer is no longer current. Review your cart.")
    return record.reply


def validate_selection(db, user, chat, c, text, selection):
    if selection is None:
        return None
    did = selection["dish_id"]
    expected = ("shared " if selection["shared"] else "add ") + did
    if text.strip().casefold() != expected.casefold():
        return d.Problem("INVALID_SELECTION", "The selected dish does not match the requested action.", 422)
    if selection["result_set_id"] is None:
        return None  # Deliberate exact menu choice, not a prior chat card.
    shown = chat.state.get("result_set") or {}
    epoch = shown.get("personalization_epoch")
    if epoch is not None:
        preferences = db.scalar(select(d.User.preferences).where(d.User.id == user.id))
        if not memory_epoch_matches(preferences, epoch):
            return d.Problem("STALE_SELECTION", "Preference memory changed. Ask for fresh options.")
    if (
        shown.get("id") != selection["result_set_id"]
        or shown.get("generation") != chat.generation
        or shown.get("cart_revision") != c.revision
        or shown.get("expires", 0) <= d.now()
        or did not in shown.get("options", [])
    ):
        return d.Problem("STALE_SELECTION", "These options are no longer current. Ask for fresh suggestions.")
    return None


# Shadow facts are advisory observations of the existing locked admission and
# completion. The observer never receives a DB/session, capability, raw lease,
# user/profile object, or an executable operation. Failures drop observation.
_SHADOW_LINES = 20
_SHADOW_MENU = 32
_SHADOW_DISH_CODE = re.compile(r"(?<![A-Za-z0-9])D[0-9]{4}(?![A-Za-z0-9])", re.IGNORECASE)


def _shadow_variant(name):
    # The authoritative catalog encodes variants in the final name suffix;
    # no separate variant column exists. Preserve the exact known suffix.
    match = re.search(r"\(([^()]+)\)$", name)
    return match.group(1) if match else None


def _shadow_lines(db, c):
    rows = list(db.scalars(
        select(d.Line).where(d.Line.cart == c.id).order_by(d.Line.id).limit(_SHADOW_LINES + 1)
    ))
    if len(rows) > _SHADOW_LINES:
        raise ValueError("Shadow line snapshot exceeds bound.")
    return [
        {
            "line_id": line.id, "dish_id": line.dish,
            "label": d.DISH[line.dish]["name"],
            "variant": _shadow_variant(d.DISH[line.dish]["name"]),
            "quantity": line.quantity, "contributor": line.contributor,
            "shared": bool(line.shared),
            "line_total": line.quantity * d.DISH[line.dish]["price"],
            "restaurant": d.REST[d.DISH[line.dish]["restaurant_id"]]["name"],
        }
        for line in rows
    ]


def _shadow_order_count(db, c):
    return db.scalar(select(func.count()).select_from(d.Order).join(
        d.Preview, d.Order.checkout == d.Preview.id
    ).where(d.Preview.cart == c.id))


def _shadow_state(db, c, owner, memory, lines):
    # No confirmation/challenge tokens or profile/address data enter this
    # detached envelope. Capture only bounded semantic state and account limit.
    pending = memory.get("pending") if isinstance(memory, dict) else None
    kind = pending.get("kind") if isinstance(pending, dict) else None
    if kind not in (
        "checkout_first", "checkout_second", "budget_challenge", "read_offer",
        "quantity_line", "swap_line", "which_card", "which_owned_line",
        "which_quantity", "which_quantity_operation", "which_budget_scope",
        "which_budget_amount", "confirm_clear_own",
    ):
        kind = None
    return {
        "cart_revision": c.revision,
        "total": sum(line["line_total"] for line in lines),
        "lines": lines,
        "hard_cap": c.rules.get("max_total"),
        "saved_budget": owner.profile["budget"],
        "extra_budget": c.extra,
        "closed": bool(c.closed),
        "order_count": _shadow_order_count(db, c),
        "group": bool(c.group),
        "pending_kind": kind,
        "read_browse": (
            memory.get("browse_context") if isinstance(memory, dict) else None
        ),
        "challenge_present": bool(c.challenge),
        "rules": {
            key: value for key, value in c.rules.items()
            if key in {"diet", "allergens", "max_total", "max_eta", "unverified_food_restriction"}
        },
    }


def _previous_cart_line(db, chat, c, user, now):
    """One recent owned line from the actual durable, same-view cart reply."""
    old = db.get(d.ChatRequest, chat.last_id) if chat.last_id else None
    if (
        old is None or old.status != "done" or old.owner != user.id
        or old.cart != c.id or old.chat_scope != chat.id
        or old.generation != chat.generation or old.revision != chat.revision
        or old.cart_revision != c.revision
        or old.reply_expires is None or old.reply_expires <= now
        or not old.created <= now < old.created + PENDING_TTL
        or not isinstance(old.reply, dict) or old.reply.get("kind") not in ("cart", "preview")
    ):
        return None
    cart = old.reply.get("cart")
    if not isinstance(cart, dict) or cart.get("cart_id") != c.id or cart.get("revision") != c.revision:
        return None
    items = cart.get("items")
    if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
        return None
    line = items[0]
    if (
        line.get("mine") is not True or not isinstance(line.get("line_id"), str)
        or not isinstance(line.get("dish_id"), str) or type(line.get("quantity")) is not int
        or not 1 <= line["quantity"] <= 100
    ):
        return None
    return line["line_id"], line["dish_id"], line["quantity"]


def _shadow_cards(db, chat, c, user, now):
    """Prove the *previous displayed* cards from its scoped durable reply.

    Legacy result_set does not carry actor/cart/scope fields. Only a matching,
    unexpired last completed request under the admitted lock can supply them.
    Do not manufacture result identity from free text or current menu rows.
    """
    shown = chat.state.get("result_set") if isinstance(chat.state, dict) else None
    if not isinstance(shown, dict):
        return None, []
    old = db.get(d.ChatRequest, chat.last_id) if chat.last_id else None
    marker = old.reply.get("result_set") if old and isinstance(old.reply, dict) else None
    options = old.reply.get("options") if old and isinstance(old.reply, dict) else None
    ids = shown.get("options")
    fields = {"actor": user.id, "cart": c.id, "scope_key": chat.id}
    if (
        old is None or old.status != "done" or old.owner != user.id
        or old.cart != c.id or old.chat_scope != chat.id
        or old.generation != chat.generation or old.revision != chat.revision
        or old.cart_revision != c.revision
        or old.reply_expires is None or old.reply_expires <= now
        or shown.get("generation") != chat.generation
        or shown.get("origin_revision") != chat.revision
        or shown.get("cart_revision") != c.revision
        or type(shown.get("expires")) not in (int, float) or shown["expires"] <= now
        or not isinstance(marker, dict) or marker.get("id") != shown.get("id")
        or marker.get("cart_revision") != c.revision
        or marker.get("expires") != shown["expires"]
        or not isinstance(ids, list) or not 1 <= len(ids) <= 3
        or len(set(ids)) != len(ids)
        or not isinstance(options, list) or len(options) != len(ids)
        or any(shown.get(key, value) != value for key, value in fields.items())
    ):
        return None, []
    epoch = shown.get("personalization_epoch")
    if epoch is not None and not memory_epoch_matches(user.preferences, epoch):
        return None, []
    cards = []
    for did, option in zip(ids, options, strict=True):
        if not isinstance(option, dict) or option.get("id") != did or did not in d.DISH:
            return None, []
        cards.append({
            "dish_id": did, "label": option["name"],
            "restaurant": option["restaurant"], "unit_price": option["price"],
            "variant": _shadow_variant(d.DISH[did]["name"]),
            "eta_minutes": option["eta_minutes"], "quantity": shown["quantity"],
        })
    return {**shown, **fields}, cards


def _shadow_policy(db, c, people, actor):
    from .catalog import combine

    host = people[c.owner]
    member_rules = {
        member_id: restrictions or {}
        for member_id, restrictions in db.execute(
            select(d.Member.user, d.Member.restrictions).where(d.Member.cart == c.id)
        )
    } if c.group else {}
    combined = dict(c.rules)
    diets = []
    for member_id, person in people.items():
        declared = member_rules.get(member_id, {})
        combined = combine(combined, {
            "allergens": person.profile["allergens"] + declared.get("allergens", [])
        })
        if declared.get("unverified_food_restriction"):
            combined["unverified_food_restriction"] = True
        own = combine({"diet": person.profile["diet"]}, {"diet": declared.get("diet")})["diet"]
        diets.append({"actor": member_id, "diet": own})
    # The legacy host profile diet and cart policy govern all lines. Private
    # guest diets bind that contributor; shared lines use all member diets.
    combined = combine(combined, {"diet": host.profile["diet"]})
    actor_diet = next(item["diet"] for item in diets if item["actor"] == actor)
    return combined, diets, actor_diet


def _shadow_admission(db, c, chat, user, rid, payload, text, *, active=False):
    from . import turn_integration as observer
    from .catalog import open_ids, travel

    if not active and not observer.observer_can_accept():
        return None
    now = d.now()
    # co.members refreshes and locks only users belonging to this cart under
    # the existing cart lock; no unrelated profile ever enters the envelope.
    people = co.members(db, c)
    if len(people) > 20 or user.id not in people:
        return None
    actor = people[user.id]
    owner = people[c.owner]
    lines = _shadow_lines(db, c)
    if any(line["contributor"] not in people for line in lines):
        return None
    proven_result, cards = _shadow_cards(db, chat, c, actor, now)
    memory = dict(chat.state)
    if active and memory.get("limit_question") and not memory.get("pending"):
        memory["pending"] = memory["limit_question"]
    if proven_result is not None:
        memory["result_set"] = proven_result
    # These are actual known rows, not a claim about the complete menu.
    # Include all cart lines, all proven visible options and explicit exact
    # catalogue code/name matches. If this set is too large, skip, not truncate.
    dish_ids = {line["dish_id"] for line in lines} | {card["dish_id"] for card in cards}
    dish_ids.update(match.group().upper() for match in _SHADOW_DISH_CODE.finditer(text) if match.group().upper() in d.DISH)
    folded = text.casefold()
    for did, dish in d.DISH.items():
        if d.REST[dish["restaurant_id"]]["city"] == owner.profile["city"] and dish["name"].casefold() in folded:
            dish_ids.add(did)
            if len(dish_ids) > _SHADOW_MENU:
                return None
    if len(dish_ids) > _SHADOW_MENU:
        return None
    opened = open_ids(db)
    menu = []
    for did in sorted(dish_ids):
        dish = d.DISH[did]
        rest = d.REST[dish["restaurant_id"]]
        row = {
            "dish_id": did, "name": dish["name"], "restaurant": rest["name"],
            "restaurant_id": dish["restaurant_id"], "unit_price": dish["price"],
            "variant": _shadow_variant(dish["name"]),
            "veg_type": dish["veg_type"], "allergens": dish["allergens"],
            "jain_friendly": dish["jain_friendly"], "spice_level": dish["spice_level"],
            "rating": dish["rating"], "restaurant_rating": rest["rating"],
            "available": rest["city"] == owner.profile["city"],
            "open": dish["restaurant_id"] in opened,
            "eta_minutes": travel(owner.profile, rest) + dish["prep_minutes"],
        }
        row["city"] = rest["city"]
        row["cuisine"] = rest["cuisine"]
        menu.append(row)
    rules, diets, actor_diet = _shadow_policy(db, c, people, actor.id)
    prefs = actor.preferences if isinstance(actor.preferences, dict) else {}
    enabled = prefs.get("enabled", True) is True
    epoch = memory_epoch(prefs) if enabled else None
    # This schema has one cart revision, bumped on membership, policy, and
    # member-profile changes. Do not invent independent version counters.
    origin = {
        "actor": actor.id, "cart": c.id, "scope_key": chat.id,
        "generation": chat.generation, "chat_revision": chat.revision + 1,
        "cart_revision": c.revision, "policy_version": c.revision,
        "profile_version": actor.version, "membership_version": c.revision,
    }
    own_lines = [{
        key: value for key, value in line.items() if key not in {"contributor", "shared"}
    } for line in lines if line["contributor"] == actor.id]
    # Retain only an ordinary read/clarification snapshot. Existing financial
    # authority stays in the original graph and is explicitly a shadow skip.
    pre = _shadow_state(db, c, owner, memory, lines)
    pre["preferences_epoch"] = memory_epoch(actor.preferences)
    financial_pending = pre["pending_kind"] in {"checkout_first", "checkout_second", "budget_challenge"}
    if financial_pending:
        question = load_pending(memory.get("pending"), actor.id, c.id)
        pre["financial_pending_current"] = bool(
            question and question.expires_at > now and (
                checkout_capability_current(db, question, chat_scope=chat.id)
                if isinstance(question, (CheckoutFirst, CheckoutSecond))
                else isinstance(question, BudgetQuestion)
                and budget_capability_current(db, question, chat_scope=chat.id)
            )
        )
    snap = observer.build_admitted_snapshot(
        **origin, now=now, memory=memory, request_key=rid, request_digest=rid,
        payload_fingerprint=payload, memory_enabled=enabled, memory_epoch=epoch,
        visible_cards=cards, own_lines=own_lines,
    )
    # Only the server can attest to missing topics in the complete catalogue.
    from .browse import resolve_browse
    if len(text) <= 200 and not financial_pending:
        task = resolve_browse(None, text).task
        if task and task.topic_status == "unavailable" and task.query:
            snap["unavailable_topic"] = task.query
    facts = {
        **origin, "is_group": bool(c.group), "is_host": c.owner == actor.id,
        "is_member": True, "closed": bool(c.closed), "original_text": text,
        "rules": {
            "diet": rules.get("diet"),
            "allergens": rules.get("allergens", []),
            "unverified_food_restriction": bool(rules.get("unverified_food_restriction")),
            "max_eta_minutes": rules.get("max_eta"),
        },
        "actor_diet": actor_diet, "saved_budget": owner.profile["budget"],
        "hard_cap": c.rules.get("max_total"), "extra_budget": c.extra,
        "lines": lines, "menu": menu,
        "group_member_diets": [item["diet"] for item in diets] if c.group else [],
    }
    facts["menu_complete"] = False
    facts["delivery_city"] = owner.profile["city"]
    facts["member_diets_by_actor"] = diets
    facts = observer.bound_facts(facts)
    return {
        "snapshot": snap, "facts": facts, "pre": pre,
        "financial_pending": financial_pending, "dispatches": [],
    }


def _shadow_completion(db, admission, c, record, memory, reply, retain):
    from . import turn_integration as observer

    owner = db.get(d.User, c.owner)
    lines = _shadow_lines(db, c)
    post = _shadow_state(db, c, owner, memory, lines)
    post["preferences_epoch"] = memory_epoch(db.get(d.User, admission.owner).preferences)
    if "read_offer" in admission.shadow:
        post["read_offer"] = admission.shadow["read_offer"]
    # Preserve only operation/outcome and proof-presence booleans, never raw
    # capability digests or tokens. The original fenced record proves receipt
    # ownership; the snapshot is collected before releasing the cart lock.
    receipts = list(db.execute(select(
        d.ChatActionReceipt.operation, d.ChatActionReceipt.outcome,
        d.ChatActionReceipt.capability_kind,
    ).where(d.ChatActionReceipt.request == record.id).limit(33)))
    if len(receipts) > 32:
        return
    admission.shadow["outcome"] = observer.materialize_legacy_outcome(
        reply=reply, pre_state=admission.shadow["pre"], post_state=post,
        actor=admission.owner, dispatches=admission.shadow["dispatches"],
        receipts=[tuple(item) for item in receipts],
        quote_authorized=retain is not None and retain[0] == "checkout",
        challenge_authorized=retain is not None and retain[0] == "budget",
        guard_state="ok", replay_state="ok",
        evidence_complete=admission.shadow.get("dispatch_complete", True),
    )


def reserve(raw, expected_user, text, request_id, cart_id, view_id=None, selection=None):
    # Separate committed expiration cleanup from raising conflict/recovery.
    # The scope transaction locks cart then chat; creation of either row for
    # a single actor/cart is serialized by the existing cart row.
    with d.transaction() as db:
        user = d.identify(db, raw)
        if user.id != expected_user.id:
            raise d.Problem("ACCOUNT_CHANGED", "Your account changed. Refresh this page.")
        c = locked_scope(db, user, cart_id)
        require_token(db, raw, user.id)
        key = scope_key(user.id, c.id, view_id)
        chat = db.get(d.Chat, key)
        if not chat:
            chat = d.Chat(id=key, owner=user.id, state={}, busy=0, revision=0, generation=1)
            db.add(chat)
            db.flush()
        if chat.active_request and chat.busy <= d.now():
            abandon(db, chat, c)
        # Reply data is bounded; the identifier/hash tombstone is not erased by
        # reset or expiry, since an arbitrary old client ID otherwise executes as new.
        db.execute(
            update(d.ChatRequest)
            .where(
                d.ChatRequest.owner == user.id,
                d.ChatRequest.cart == c.id,
                d.ChatRequest.reply_expires <= d.now(),
            )
            .values(reply=None, reply_expires=None)
        )
        rid = request_key(user.id, c.id, request_id)
        payload = hash_object([text, c.id] if view_id is None and selection is None else [text, c.id, view_id, selection])
        record = db.get(d.ChatRequest, rid)
        if record:
            # Return the error out of the transaction so expiry cleanup and
            # interrupted-state transitions above actually commit.
            if record.payload_hash not in (payload, "legacy-unavailable"):
                return d.Problem("REQUEST_ID_CONFLICT", "This request ID was already used with different text.")
            try:
                return cached(db, chat, record, c)
            except d.Problem as exc:
                return exc
        if chat.busy > d.now():
            return d.Problem("BUSY", "Finish the previous message first.")
        raw_lease = d.uid()
        if problem := validate_selection(db, user, chat, c, text, selection):
            # A rejected selection is still a received payload. Bind its ID
            # without admitting a graph, advancing the visible revision or
            # discarding another valid result. Never repurpose it later.
            db.add(d.ChatRequest(
                id=rid, owner=user.id, cart=c.id, chat_scope=key, payload_hash=payload,
                generation=chat.generation, revision=chat.revision,
                status="rejected", cart_revision=c.revision,
                reply={"code": problem.body["code"], "message": problem.body["message"], "status": problem.status},
                reply_expires=d.now() + REPLY_SECONDS,
            ))
            return problem
        active = None
        if not c.group and selection is None and os.getenv("GENIE_CONVERSATION_MODE") in {"reads", "verified", "full"}:
            from .conversation_runtime import eligible
            if kind := eligible(text, chat.state):
                active = {}
                try:
                    with db.begin_nested():
                        active = _shadow_admission(db, c, chat, user, rid, payload, text, active=True) or {}
                except Exception:  # noqa: BLE001 - fail closed on snapshot errors
                    # Distinguish a failed snapshot from a non-candidate. Never
                    # retry an admitted edit through another interpreter.
                    active = {}
                active["kind"] = kind
        shadow = None
        if os.getenv("GENIE_TURN_OBSERVER", "legacy").strip().lower() == "shadow":
            try:
                # Keep any observation-side query/validation error inside a
                # savepoint, particularly PostgreSQL transaction-abort errors.
                with db.begin_nested():
                    shadow = _shadow_admission(db, c, chat, user, rid, payload, text)
            except Exception:  # noqa: BLE001 - never alter legacy admission
                shadow = None
        from .cart_actions import literal_followup_quantity
        from .swap_intents import named_swap

        literal_edit = literal_followup_quantity(text)
        replacement = named_swap(text, d.DISH, d.REST)
        prior_line = (
            _previous_cart_line(db, chat, c, user, d.now())
            if selection is None and (
                (literal_edit is not None and not literal_edit.target)
                or (replacement is not None and replacement.previous_line)
            )
            else None
        )
        # A new turn supersedes this visible scope, not other tabs.
        discard_visible_reply(db, chat)
        chat.busy = d.now() + LEASE_SECONDS
        chat.revision += 1
        chat.active_request = rid
        db.add(
            d.ChatRequest(
                id=rid, owner=user.id, cart=c.id, chat_scope=key, payload_hash=payload,
                generation=chat.generation, revision=chat.revision,
                lease=d.digest(raw_lease), status="running", cart_revision=c.revision,
            )
        )
        preferences = user.preferences if isinstance(user.preferences, dict) else {}
        enabled = preferences.get("enabled", True) is True
        return Admission(
            user.id, c.id, key, rid, chat.revision, chat.generation,
            raw_lease, dict(chat.state), view_id, selection, c.revision,
            payload, enabled, memory_epoch(preferences) if enabled else None,
            getattr(user, "version", None), shadow, active, prior_line,
        )


def reset(db, user, cart_id, raw, view_id=None):
    c = locked_scope(db, user, cart_id)
    require_token(db, raw, user.id)
    key = scope_key(user.id, c.id, view_id)
    chat = db.get(d.Chat, key)
    if not chat:
        return
    if chat.busy > d.now():
        raise d.Problem("BUSY", "Wait for the previous reply.")
    abandon(db, chat, c)
    chat.generation += 1
    chat.revision += 1



def owns(chat, record, raw_lease):
    return (
        chat is not None and record is not None
        and record.status == "running" and record.lease == d.digest(raw_lease)
        and chat.active_request == record.id and chat.id == record.chat_scope and chat.owner == record.owner
        and chat.generation == record.generation
        and chat.revision == record.revision
        and chat.busy > d.now()
    )


def guard(db, user, raw_lease, fn=None, args=None, *, raw):
    # Lookup lease to determine its scope, then take the cart lock BEFORE
    # rereading the request and the current chat. Never trust a header alone.
    rid, cid = db.execute(
        select(d.ChatRequest.id, d.ChatRequest.cart).where(
            d.ChatRequest.lease == d.digest(raw_lease), d.ChatRequest.owner == user.id
        )
    ).first() or (None, None)
    if rid is None:
        raise d.Problem("CHAT_STALE", "This chat request is no longer active.")
    c = locked_scope(db, user, cid)
    require_token(db, raw, user.id)
    record = db.get(d.ChatRequest, rid, populate_existing=True)
    chat = db.get(d.Chat, record.chat_scope, populate_existing=True) if record and record.chat_scope else None
    if not owns(chat, record, raw_lease) or record.cart_revision != c.revision:
        raise d.Problem("CHAT_STALE", "This chat request is no longer active.")
    if chat.state.get("active_history_request") == record.id:
        epoch = chat.state.get("active_history_epoch")
        people = co.members(db, c)
        if user.id not in people or not memory_epoch_matches(people[user.id].preferences, epoch):
            raise d.Problem("CHAT_STALE", "Preference memory changed. Ask for fresh options.")
    args = args or {}
    if fn in (co.change, co.preview, co.cart) and (args.get("cart_id") or user.id) != cid:
        raise d.Problem("CHAT_STALE", "This chat request belongs to a different cart.")
    if fn is catalogue and args.get("cart_id") != cid:
        # The combined effective-policy catalogue acquires its own cart lock.
        # Internal chat reads must remain bound to this exact admitted cart,
        # not bypass policy or take a second cart's lock in reverse order.
        raise d.Problem("CHAT_STALE", "This chat search belongs to a different cart.")
    if fn is co.place:
        quoted_cart = db.scalar(
            select(d.Preview.cart).where(
                d.Preview.id == d.digest(args["confirmation_id"]), d.Preview.owner == user.id
            )
        )
        if quoted_cart != c.id:
            raise d.Problem("CHAT_STALE", "This approval belongs to a different cart.")
    return record


def bind_history_epoch(admission, raw, epoch):
    """Fence this precise authorized actor/cart/view before personalized writes."""
    with d.transaction() as db:
        user = d.identify(db, raw)
        record = guard(db, user, admission.lease, raw=raw)
        if record.chat_scope != admission.key:
            raise d.Problem("CHAT_STALE", "This chat request belongs to an earlier view.")
        people = co.members(db, db.get(d.Cart, record.cart))
        if user.id not in people or not memory_epoch_matches(people[user.id].preferences, epoch):
            raise d.Problem("CHAT_STALE", "Preference memory changed. Ask for fresh options.")
        chat = db.get(d.Chat, admission.key, populate_existing=True)
        chat.state = {**chat.state, "active_history_request": record.id, "active_history_epoch": epoch}


def before_action(db, record, operation, args):
    # Chat currently authorizes at most one identical action per turn. An
    # accidental repeated internal call with exactly the same typed payload
    # is recovery, not another user authorization.
    payload = hash_object(args)
    key = hash_object([record.id, operation, payload])
    if db.get(d.ChatActionReceipt, key):
        raise recovery(db, record)
    return key, payload


def after_action(db, record, operation, marker, outcome="OK", *, capability=None):
    key, payload = marker
    record.cart_revision = db.get(d.Cart, record.cart).revision
    kind, raw_token = capability or (None, None)
    if raw_token:
        chat = db.get(d.Chat, record.chat_scope)
        if chat and chat.state.get("active_history_request") == record.id:
            epoch = chat.state.get("active_history_epoch")
            proof = {"actor": record.owner, "epoch": epoch}
            digest = d.digest(raw_token)
            if kind == "checkout":
                db.flush()
                quote = db.get(d.Preview, digest)
                if quote and (quote.owner, quote.cart) == (record.owner, record.cart):
                    quote.snapshot = {**quote.snapshot, CAPABILITY_EPOCH: proof}
            elif kind == "budget":
                cart = db.get(d.Cart, record.cart)
                if cart.owner == record.owner and cart.challenge.get("key") == digest:
                    cart.challenge = {**cart.challenge, CAPABILITY_EPOCH: proof}
    db.add(
        d.ChatActionReceipt(
            id=key, request=record.id, operation=operation,
            payload_hash=payload, outcome=outcome,
            capability_kind=kind, capability_hash=d.digest(raw_token) if raw_token else None,
        )
    )


def scrub(reply):
    # Visible output only, never raw confirmation/allowance IDs or full
    # address, bearer, or prompt. Keep None fields for API replay compatibility.
    if isinstance(reply, dict):
        forbidden = {
            "confirmation_id", "second_confirmation_id", "budget_challenge",
            "token", "address", "password", "authorization",
        }
        return {
            k: (None if k.lower() in forbidden else scrub(v))
            for k, v in reply.items()
        }
    if isinstance(reply, list):
        return [scrub(v) for v in reply]
    return reply


def complete(admission, memory, reply, raw):
    with d.transaction() as db:
        # No model or stream work under this lock. Do not rely on a revision
        # that could be reused after reset/recreation: check generation AND lease.
        c = db.scalar(
            select(d.Cart).where(d.Cart.id == admission.cart).with_for_update()
        )
        if not c:
            return False
        chat = db.get(d.Chat, admission.key)
        record = db.get(d.ChatRequest, admission.request)
        if not owns(chat, record, admission.lease) or record.owner != admission.owner or record.cart != c.id:
            if chat and chat.active_request == admission.request and record and record.status == "running":
                abandon(db, chat, c)
            return False
        try:
            require_token(db, raw, admission.owner)
        except d.Problem:
            abandon(db, chat, c)
            return False
        if record.cart_revision != c.revision:
            abandon(db, chat, c)
            return False
        epoch = memory.get("reply_personalization_epoch")
        if epoch is not None:
            people = co.members(db, c)
            if admission.owner not in people or not memory_epoch_matches(people[admission.owner].preferences, epoch):
                abandon(db, chat, c)
                return False
        if reply is None:
            abandon(db, chat, c)
        else:
            # Even a normally returning graph must not leave newly issued
            # authority behind unless its final reply presents the matching,
            # still-current typed question. This is the same owned cart lock
            # used to create the capability receipt.
            retain = retained_capability(db, record, c, memory, reply)
            revoke_issued(db, chat, c, record, retain)
            chat.state = memory
            chat.busy = 0
            chat.active_request = None
            # last_id now points at the hashed ledger ID for this visible
            # scope. No other tab's response is invalidated by a read-only turn.
            chat.last_id = record.id
            record.status = "done"
            record.reply = scrub(reply)
            record.reply_expires = d.now() + REPLY_SECONDS
            record.cart_revision = c.revision
            record.lease = None
            if admission.shadow is not None:
                try:
                    with db.begin_nested():
                        _shadow_completion(db, admission, c, record, memory, reply, retain)
                except Exception:  # noqa: BLE001 - observation must not alter completion
                    admission.shadow.pop("outcome", None)
        return True


def delivery(raw, expected_user, request_id, cart_id, view_id=None):
    """Revalidate completion at delivery, not merely at graph finish.

    Independent HTTP streams can still arrive out of order; the browser must
    ignore old request/scope envelopes. The server never intentionally emits
    an obsolete final payload after a newer state already committed.
    """
    with d.transaction() as db:
        user = d.identify(db, raw)
        if user.id != expected_user.id:
            raise d.Problem("ACCOUNT_CHANGED", "Your account changed. Refresh this page.")
        c = locked_scope(db, user, cart_id)
        require_token(db, raw, user.id)
        chat = db.get(d.Chat, scope_key(user.id, c.id, view_id))
        record = db.get(d.ChatRequest, request_key(user.id, c.id, request_id))
        if not chat or not record:
            raise d.Problem("CHAT_STALE", "This request is no longer current. Review current state.")
        cached(db, chat, record, c)
        return {"request_id": request_id, "generation": record.generation, "revision": record.revision}
