"""A graph run handles one customer turn. PostgreSQL checkpoints the next allowed action."""

import asyncio
import json
import logging
import os
import re
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import ValidationError
from sqlalchemy import select

from . import chat_replay as replay
from . import db as d
from . import replies
from .browse import (
    BrowseFrame,
    explicit_excluded_alternative,
    resolve_browse,
    social_response,
    surface,
)
from .browse_ranking import cheapest_matches, remove_cheapest
from .cart_actions import (
    ChoiceReference,
    GroundingError,
    Operation,
    QuantityOperation,
    category_only_order,
    compound_clear_edit,
    ground_order,
    ground_replacement,
    line_matches_target,
    literal_add_clause,
    literal_followup_quantity,
    natural_cart_request,
    natural_line_edit,
    negated_removal,
    negative_action,
    order_spend,
    pending_card_answer,
    quantity_like,
    restaurant_only_order,
    runtime_quantity_operation,
    visible_choice_reference,
)
from .catalog import combine, normalize
from .checkout_intents import checkout_alias, checkout_statement
from .commerce import clear_unverified_food_restriction, declare_chat_allergens
from .food_declarations import correction_target
from .history import (
    HISTORY_WINDOW,
    HistoryGroundingError,
    HistoryQuery,
    explicit_last_reorder,
    history_query,
    load_owned_history,
    preference_command,
    preference_update,
    query_from_task,
)
from .history_epoch import memory_epoch, memory_epoch_matches, with_memory_epoch
from .intent import (
    Intent,
    cart_edit_target,
    food_declaration,
    model_intent,
    order_constraints,
    parse,
    quantity_request,
    requested_action,
    requested_allergens,
)
from .money import MoneyRange, additional_browse, candidate_unit_bounds, parse_money
from .order_intents import order_reply, parse_order_request, select_owned_order
from .pending import (
    PENDING_TTL,
    BudgetQuestion,
    CardChoiceProof,
    CardChoiceQuestion,
    CartEdit,
    CheckoutFirst,
    CheckoutSecond,
    LiteralLimitQuestion,
    LiteralLimitTurn,
    QuantityQuestion,
    ReadOffer,
    ReplacementQuestion,
    SwapQuestion,
    budget_capability_current,
    checkout_capability_current,
    line_options,
    load_pending,
    matching_line,
    revoke_chat_capability,
    scope_fields,
)
from .policy import group_browse_scope
from .swap_intents import (
    comparative_swap,
    exact_dish_ids,
    multi_target_replacement,
    named_swap,
    replacement_answer,
    split_venue,
    swap_shaped,
)

log = logging.getLogger(__name__)
weather_cache = {}


async def weather(city):
    if os.getenv("WEATHER", "off") != "on":
        return None
    ts, value = weather_cache.get(city, (0, None))
    if time.monotonic() - ts < 900 and ts:
        return value
    lat, lng = d.CENTRES[city]
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            res = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lng,
                    "current": "temperature_2m,precipitation",
                },
            )
            current = res.json()["current"]
            value = (
                "rain"
                if current["precipitation"] > 0
                else "heat"
                if current["temperature_2m"] >= 32
                else "clear"
            )
            weather_cache[city] = (time.monotonic(), value)
            return value
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        return None


def rank(dish, prefs, favourites, hour, conditions):
    name = dish["name"].lower()
    score = dish["rating"] - 0.01 * dish["eta_minutes"]
    reasons = []

    def boost(pattern, label):
        nonlocal score
        if re.search(pattern, name):
            score += 1
            reasons.append(label)

    if 5 <= hour < 11:
        boost("dosa|idli|upma|paratha", "breakfast")
    elif 11 <= hour < 16:
        boost("rice|thali|salad|biryani", "lunch")
    elif 16 <= hour < 19:
        boost("puri|vada|chaat", "evening snack")
    else:
        boost("khichdi|biryani|paneer|dal", "dinner")
    if conditions == "rain":
        boost("vada|pav|khichdi", "rainy weather")
    if conditions == "heat":
        boost("salad|custard|rasmalai", "warm weather")
    if prefs.get("enabled", True):
        if dish["id"] in favourites:
            score += 3
            reasons.append("ordered before")
        if prefs.get("cuisine") and prefs["cuisine"].lower() == dish["cuisine"].lower():
            score += 2
            reasons.append("favourite cuisine")
        if (prefs.get("spice") == "mild" and dish["spice_level"] <= 2) or (
            prefs.get("spice") == "spicy" and dish["spice_level"] >= 4
        ):
            score += 1
            reasons.append("spice preference")
    return score, reasons


class Flow(TypedDict):
    phase: str
    result: dict


def result(text, kind="answer", **data):
    return {"result": {"text": text, "kind": kind, **data}}


YES = {
    "yes",
    "yes please",
    "confirm",
    "confirm order",
    "haan",
    "ha",
    "हाँ",
    "हां",
    "place it",
    "yes confirm",
    "yes place it",
    "confirm again",
}
NO = {
    "no",
    "nope",
    "stop",
    "no thanks",
    "nahi",
    "nahin",
    "don't place it",
    "cancel checkout",
}


READ_YES = {
    "yes do it", "yes, do it", "yes, please do it", "haan kardo", "haan kar do",
    "ha kardo", "ha kar do", "हाँ कर दो", "sure", "go ahead", "okay", "ok", "yes please do it",
    # Courteous affirmatives are valid for READ offers only. Never
    # extend checkout/budget YES sets.
    "haan ji", "ha ji", "han ji", "हाँ जी", "हां जी",
}
BUDGET_YES = {"yes", "yes please", "haan", "ha", "हाँ", "हां", "raise the limit"}
READ_ACCEPT = BUDGET_YES - {"raise the limit"} | READ_YES
DECLINE = NO | {
    "no, don't do it", "no don't do it", "don't do it", "not now", "mat karo", "no, cancel it", "no cancel it",
    "nahi chahiye", "nahin chahiye", "nahi ji", "नहीं चाहिए", "नहीं जी", "no thank you",
}
CART_READ = {"cart", "view cart", "show cart", "show my cart"}

# Only an entire authored statement starts/consumes a clear capability.
# A normalized question/quoted/conditional instruction is not authority.
_CLEAR_START = re.compile(
    r"(?:please\s+)?(?:clear\s+(?:(?:my|the)\s+)?cart(?:\s+items)?"
    r"|empty\s+my\s+cart)(?:\s+please)?[.!]*",
    re.IGNORECASE,
)
_CLEAR_CONFIRM = re.compile(r"confirm clear[.!]*", re.IGNORECASE)


class Turn:
    def __init__(
        self,
        client,
        user,
        text,
        memory,
        cart_id,
        request_id,
        notify,
        live,
        evaluation=False,
        raw=None,
        admission=None,
    ):
        self.client, self.user, self.text, self.mem = client, user, text, memory
        self.s = text.casefold().replace("’", "'").strip(" \n.!?,")
        self.cart_id, self.request_id = cart_id, request_id
        self.notify = notify
        self.trace = []
        self.usage = {}
        self.live = live
        self.evaluation = evaluation
        self.raw, self.admission = raw, admission
        self.reply_search = False
        self.personalization_epoch = None
        self.scope = {"cart_id": cart_id} if cart_id else {}

    async def tool(self, name, **args):
        started = time.monotonic()
        answer = await self.client.call_tool(
            name, {k: v for k, v in args.items() if v is not None}
        )
        data = answer.structuredContent
        if answer.isError or not data:
            raise RuntimeError("Tool failed: " + name)
        row = {
            "name": name,
            "ms": round(1000 * (time.monotonic() - started)),
            "code": data.get("code") or "OK",
        }
        self.trace.append(row)
        shadow = getattr(self.admission, "shadow", None)
        if shadow is not None and name == "add_to_cart":
            try:
                from . import turn_integration
                turn_integration.note_cart_dispatch(shadow, args, data)
            except Exception:  # noqa: BLE001 - observation only
                shadow["dispatch_complete"] = False
        if self.notify:
            await self.notify({"tool": row})
        return data

    def direct_write(self, operation, args, callback):
        """Fence in-process chat writes under the same receipt contract as MCP."""
        with d.transaction() as db:
            actor = d.identify(db, self.raw)
            record = replay.guard(db, actor, self.admission.lease, raw=self.raw)
            marker = replay.before_action(db, record, operation, args)
            value = callback(db, actor)
            replay.after_action(db, record, operation, marker)
            return value

    def restriction_clarification(self):
        names = self.mem.get("unverified_restrictions", [])
        if names:
            return result(
                "I can’t safely check " + ", ".join(names)
                + ". The catalogue only has peanut, tree nut, dairy, gluten, egg, shellfish and soy filters. "
                "I won’t add food or review an order while this is unresolved. "
                "If one was entered in error, say 'clear unverified restriction: ' followed by its exact name; "
                "otherwise verify ingredients separately.",
                "clarify",
            )

    async def record_food_restrictions(self):
        declaration = food_declaration(self.text)
        known, unknown = sorted(declaration.allergens), sorted(declaration.unknown)
        if known or unknown or declaration.diet:
            prior_unknown = set(self.mem.get("unverified_restrictions", []))
            # Commit the scoped typed declaration through the same replay fence
            # as every chat-side mutation, with its full literal payload.
            try:
                self.direct_write(
                    "declare_food_restrictions",
                    {"allergens": known, "unresolved": bool(unknown), "unknown": unknown, "diet": declaration.diet},
                    lambda db, actor: declare_chat_allergens(
                        db, actor, self.cart_id, known,
                        unresolved=bool(unknown), unknown=unknown, diet=declaration.diet,
                    ),
                )
            except d.Problem as problem:
                return result(str(problem), "blocked")
            self.mem["rules"] = combine(
                self.mem.get("rules", {}), {"allergens": known, "diet": declaration.diet}
            )
            if unknown:
                self.mem["unverified_restrictions"] = sorted(prior_unknown | set(unknown))
                return self.restriction_clarification()
        if declaration.clarify:
            return result(declaration.clarify, "clarify")
        return None

    def save_question(self, question):
        self.question = question
        self.mem["pending"] = question.model_dump(mode="json")
        if self.personalization_epoch is not None:
            self.mem["pending_personalization_epoch"] = self.personalization_epoch
        else:
            self.mem.pop("pending_personalization_epoch", None)

    def retire_dishes(self, dish_ids):
        old = self.mem.get("retired_dish_ids", [])
        if not isinstance(old, list):
            old = []
        if not isinstance(dish_ids, list):
            dish_ids = []
        self.mem["retired_dish_ids"] = list(dict.fromkeys(
            [x for x in old if isinstance(x, str)] + [x for x in dish_ids if isinstance(x, str)]
        ))[-100:]

    def retire_options(self):
        shown = self.mem.pop("result_set", None)
        if isinstance(shown, dict):
            self.retire_dishes(shown.get("options", []))
        self.retire_dishes(self.mem.pop("options", []))
        self.mem.pop("options_revision", None)
        self.mem.pop("options_spend", None)

    def personalization_current(self, epoch):
        with d.transaction(False) as db:
            preferences = db.scalar(select(d.User.preferences).where(d.User.id == self.user.id))
        return memory_epoch_matches(preferences, epoch)

    def clear_history_context(self):
        for key in ("browse_context", "browse_personalization_epoch", "reply_context"):
            self.mem.pop(key, None)

    def invalidate_stale_personalization(self):
        self.mem.pop("reply_personalization_epoch", None)
        epoch = self.mem.get("browse_personalization_epoch")
        if epoch is not None and not self.personalization_current(epoch):
            self.clear_history_context()
        shown = self.mem.get("result_set") or {}
        stale_selection = False
        epoch = shown.get("personalization_epoch")
        if epoch is not None and not self.personalization_current(epoch):
            reference = self.current_choice_ref
            explicit = bool(re.match(r"^(?:add|order|shared)\s+d\d{4}", self.s))
            token = self.admission.selection and self.admission.selection.get("result_set_id")
            stale_selection = bool(reference and (
                reference.visible_only or reference.index is not None or token or (
                    not explicit and reference.dish_id in shown.get("options", [])
                )
            ))
            self.retire_options()
            self.clear_history_context()
        epoch = self.mem.get("pending_personalization_epoch")
        stale_pending = epoch is not None and not self.personalization_current(epoch)
        if stale_pending:
            self.discard_question()
            self.clear_history_context()
        return stale_selection or (stale_pending and self.s in (YES | READ_YES | BUDGET_YES))

    def bind_personalized_action(self):
        if self.personalization_epoch is not None:
            replay.bind_history_epoch(self.admission, self.raw, self.personalization_epoch)

    def revoke_question(self, raw):
        kind = raw.get("kind") if isinstance(raw, dict) else None
        if not isinstance(kind, str) or kind not in {
            "checkout_first", "checkout_second", "preview", "second", "budget_challenge", "budget",
        }:
            return
        try:
            # Exact capability revocation is itself a chat-side write. Guard
            # actor, cart, visible generation/lease and receipt atomically.
            self.direct_write(
                "revoke_chat_capability", {"pending": raw},
                lambda db, actor: revoke_chat_capability(db, actor, self.cart_id, raw, chat_scope=self.admission.key),
            )
        except d.Problem:
            pass  # expired/unauthorized workers cannot revoke another turn

    def discard_question(self, *, retire=True, revoke=True):
        raw = self.mem.pop("pending", None)
        self.mem.pop("pending_personalization_epoch", None)
        if retire and isinstance(self.question, (QuantityQuestion, SwapQuestion, ReplacementQuestion)):
            if isinstance(self.question, ReplacementQuestion):
                self.mark_replacement_denials(self.question)
            else:
                self.retire_dishes([line.dish_id for line in self.question.lines])
        if retire and isinstance(self.question, CardChoiceQuestion):
            self.retire_card_question(self.question)
        if revoke:
            self.revoke_question(raw)
        self.question = None

    def retire_card_question(self, question):
        ids = list(question.proof.options)
        previous = replay.retired_ids(self.mem.get("retired_card_choice_ids"))
        self.mem["retired_card_choice_ids"] = list(dict.fromkeys(previous + ids))[-100:]
        self.retire_dishes(ids)

    async def ask_card_choice(self, shown, quantity):
        try:
            proof = CardChoiceProof.model_validate(shown)
        except ValueError:
            return result("These options have expired. Ask for fresh suggestions.", "clarify")
        admission = self.admission
        if (
            not admission or admission.selection is not None
            or proof.generation != admission.generation
            or proof.origin_revision != admission.revision - 1
            or proof.cart_revision != admission.cart_revision
            or proof.expires <= d.now()
            or any(did not in d.DISH for did in proof.options)
            or (proof.personalization_epoch is not None
                and not self.personalization_current(proof.personalization_epoch))
        ):
            return result("These options have expired. Ask for fresh suggestions.", "clarify")
        cart = await self.tool("view_cart", **self.scope)
        if (
            not cart["ok"] or cart["closed"]
            or (cart["cart_id"], cart["revision"]) != (admission.cart, proof.cart_revision)
        ):
            return result("The cart changed. Ask for fresh suggestions.", "clarify")
        question = CardChoiceQuestion(
            actor=self.user.id, cart=admission.cart, revision=cart["revision"],
            generation=admission.generation, view_scope_hash=admission.key,
            issue_revision=admission.revision, quantity=quantity, proof=proof,
            expires_at=min(proof.expires, d.now() + PENDING_TTL),
        )
        self.personalization_epoch = proof.personalization_epoch
        self.save_question(question)
        # Denial-only tombstones survive expiry, reset and another view's
        # ambiguous bare-code reply. They never authorize a new selection.
        self.retire_card_question(question)
        labels = "; ".join(
            f"{i + 1}: {d.DISH[did]['name']} from {d.REST[d.DISH[did]['restaurant_id']]['name']}"
            f" (₹{d.DISH[did]['price']} each)"
            for i, did in enumerate(proof.options)
        )
        return result(f"Which option should I add {quantity} of? {labels}. Say its exact name or option number.", "clarify")

    async def answer_card_question(self, question):
        admission = self.admission
        did = pending_card_answer(self.text, question.proof.options, d.DISH, d.REST)
        valid = (
            did is not None and admission is not None and admission.selection is None
            and question.actor == admission.owner and question.cart == admission.cart
            and question.view_scope_hash == admission.key
            and question.generation == admission.generation
            and question.issue_revision == admission.revision - 1
            and question.revision == admission.cart_revision
            and question.expires_at > d.now()
            and (question.proof.personalization_epoch is None
                 or self.personalization_current(question.proof.personalization_epoch))
        )
        self.discard_question()
        if not valid or not await self.current_question_cart(question):
            return result("That choice is no longer active. Ask for fresh options or state the full action.", "clarify")
        self.card_choice_source = question
        self.current_choice_ref = ChoiceReference(
            dish_id=did, quantity=question.quantity, visible_only=True,
        )
        return {"phase": "choice"}

    def init_pending(self):
        self.question = load_pending(
            self.mem.get("pending"), self.user.id, self.cart_id or self.user.id,
        )
        # Old JSON lacked scope, expiry and typed approval purpose. Never
        # recover its authority. Preserve only fail-closed bare-ID handling.
        if self.mem.pop("quantity_followup", None) or self.mem.pop("swap_followup", None):
            self.mem["require_explicit_dish"] = True
        self.mem.pop("swap_followup", None)
        self.mem.pop("continuation", None)
        if not self.question or self.question.expires_at <= d.now():
            self.discard_question()

    async def current_question_cart(self, question):
        cart = await self.tool("view_cart", **self.scope)
        if (
            not cart["ok"] or cart["closed"]
            or (cart["cart_id"], cart["revision"]) != (question.cart, question.revision)
            or question.expires_at <= d.now()
        ):
            self.discard_question()
            self.retire_options()
            return None
        return cart

    async def route(self, state):
        s = self.s
        clear_request = self.mem.pop("clear_request", None)
        recent_swap = self.mem.pop("recent_swap", None)
        full = os.getenv("GENIE_CONVERSATION_MODE") == "full"
        self.mem.pop("limit_question", None)
        # Never feed OFF-only literal questions into the active/model bridge.
        # Any new turn consumes this separate one-purpose question, even if
        # the turn is unrelated, declined, interrupted or changed mode.
        literal_limit_question = self.mem.pop("literal_limit_question", None)
        self.active = getattr(self.admission, "active", None) if self.live and not self.cart_id else None
        self.swap_answer = None
        self.quantity_followup = None
        self.quantity_line_id = None
        self.current_choice_ref = None
        self.literal_add = None
        self.fresh_literal_add = None
        self.card_choice_source = None
        self.bare_choice_revision = None
        choice_error = None
        self.prior_visible = None
        shown = self.mem.get("result_set") or {}
        options = shown.get("options", [])
        try:
            self.literal_add = literal_add_clause(self.text)
            self.current_choice_ref = visible_choice_reference(
                self.text, options if isinstance(options, list) else [], d.DISH, d.REST,
            )
        except GroundingError as problem:
            choice_error = str(problem)
        self.init_pending()
        order_focus = self.mem.get("order_status_context")
        order_request = parse_order_request(self.text, context=bool(order_focus))
        if order_request is None:
            # Order references are immediate, view-scoped conversation context,
            # not a durable authority that survives an unrelated browse turn.
            self.mem.pop("order_status_context", None)
        if self.invalidate_stale_personalization():
            return result("Preference memory changed. Ask for fresh options or review your current cart.", "clarify")
        if full:
            self.usage["conversation_path"] = "policy"
        if _CLEAR_START.fullmatch(s) or _CLEAR_CONFIRM.fullmatch(s):
            if not full:
                self.discard_question()
                self.retire_options()
                return result("I can’t clear the whole cart by chat here. Use the cart’s Remove controls.", "clarify")
            return await self.clear_personal(clear_request)
        if full and clear_request and s in (YES | READ_YES | BUDGET_YES):
            self.discard_question()
            return result("Nothing was cleared or ordered. Say ‘clear my cart’ to start again.", "clarify")
        if s in DECLINE:
            self.discard_question()
            self.retire_options()
            return result("Okay. I haven’t placed an order. Your cart is still here.", "declined")
        # New placement phrases are checkout-only. Never interpret them as
        # menu selections, read offers, budget approval, or clear confirmation.
        natural_checkout = checkout_alias(self.text)
        if natural_checkout is not None:
            # Denial of a compound placement must not discard genuine food
            # declarations. Preserve the existing restriction hook before
            # considering either a refusal or any checkout authority.
            problem = await self.record_food_restrictions()
            if problem:
                self.discard_question()
                self.retire_options()
                return problem
            if (
                natural_checkout != "approve" or clear_request
                or not isinstance(self.question, (CheckoutFirst, CheckoutSecond))
                or self.admission is None or self.admission.selection is not None
                or (checkout_statement(self.text) not in YES and self.admission.view_id is None)
            ):
                self.discard_question()
                self.retire_options()
                return result("I haven't placed an order. Review your cart and confirm the exact quote first.", "clarify")
            return {"phase": "approval"}
        # A read-only offer can accept conversational affirmatives that are
        # never valid budget/checkout authorizations.
        if s in YES or s in READ_YES or s in BUDGET_YES:
            # Preserve the declaration precondition before any approval.
            problem = await self.record_food_restrictions()
            if problem:
                self.discard_question()
                self.retire_options()
                return problem
            return {"phase": "approval"}
        cart_request = natural_cart_request(self.text)
        if s in CART_READ or cart_request == "read":
            if isinstance(self.question, (CheckoutFirst, CheckoutSecond, BudgetQuestion, CardChoiceQuestion)):
                self.discard_question()
            cart = await self.tool("view_cart", **self.scope)
            if not cart["ok"]:
                self.discard_question()
                self.retire_options()
                return result(cart["message"], "blocked")
            if self.question and (self.question.cart, self.question.revision) != (
                cart["cart_id"], cart["revision"]
            ):
                self.discard_question()
            # The displayed cart is now the user's immediate reference.
            # Keep typed line/read-offer questions, but a prior recommendations
            # list is no longer implicit authority for "add it"/ordinal picks.
            self.retire_options()
            if cart_request == "read" and "order total" in s and (order_focus or not cart["items"]):
                return result("Do you mean a placed order or the current cart? Name its order ID or ask for the cart total.", "clarify")
            return result(f"Your cart totals ₹{cart['total']}.", "cart", cart=cart)
        # Social turns are a local read-only acknowledgement, not a food
        # inference. Preserve the current read task and safe questions, but
        # never keep payment or checkout authority across a topic interruption.
        social = social_response(self.text)
        if social:
            if isinstance(self.question, (CheckoutFirst, CheckoutSecond, BudgetQuestion)):
                self.discard_question()
                social += " Your previous confirmation expired; please review your cart again."
            if isinstance(self.question, CardChoiceQuestion):
                self.discard_question()
            self.social_turn = True
            return result(social, "clarify")
        # Explicitly new actions abandon questions. Ambiguous answers to a
        # line-selection question remain questions, never bare-ID additions.
        line_question = self.question if isinstance(self.question, (QuantityQuestion, SwapQuestion, ReplacementQuestion)) else None
        card_question = self.question if isinstance(self.question, CardChoiceQuestion) else None
        if not line_question and not card_question and self.question:
            self.discard_question()
        correction = correction_target(self.text)
        if s == "clear unverified restriction" or correction:
            self.discard_question()
            self.retire_options()
            # Scoped correction never relaxes saved or known restrictions and
            # never retracts another member's declarations.
            try:
                changed, remaining = self.direct_write(
                    "clear_unverified_restriction",
                    {"label": correction},
                    lambda db, actor: clear_unverified_food_restriction(
                        db, actor, self.cart_id, correction,
                    ),
                )
            except d.Problem as problem:
                return result(str(problem), "blocked")
            if remaining:
                self.mem["unverified_restrictions"] = remaining
            else:
                self.mem.pop("unverified_restrictions", None)
            if not changed:
                message = (
                    "Please name the exact unverified restriction that was entered in error."
                    if remaining else "There is no unverified restriction of yours to clear."
                )
                return result(message, "clarify")
            if remaining:
                return result(
                    "I cleared that restriction only. The other unverified restrictions still apply.",
                    "clarify",
                )
            return result(
                "I cleared your unverified restriction. Known and saved restrictions still apply.",
                "clarify",
            )
        if negated_removal(self.text):
            self.discard_question()
            self.retire_options()
            return result("Okay, I will keep that item in your cart.", "clarify")
        problem = await self.record_food_restrictions()
        if problem:
            self.discard_question()
            self.retire_options()
            return problem
        if compound_clear_edit(self.text):
            # Never turn a refused clear into actionable menu cards. Confirm
            # clear separately in the existing supported mode, then begin a
            # fresh explicit action. Preserve any food declarations above.
            self.discard_question()
            self.retire_options()
            if full and not self.cart_id:
                guidance = "Say ‘clear the cart’, then reply ‘confirm clear’. Afterwards, ask for your next item."
            else:
                guidance = "Use the cart’s Remove controls first. Afterwards, ask for your next item."
            return result("I haven’t cleared or changed any items. These need separate actions. " + guidance, "clarify")
        swap = named_swap(self.text, d.DISH, d.REST)
        if full and not (swap and swap.single_unit) and re.search(
            r"\b(?:add|order|remove|swap|replace|increase|decrease|make)\b.*\b(?:and|aur|then)\s+"
            r"(?:(?:then|also|please) )?(?:add|remove|order|swap|replace|double|make|increase|decrease|isko|ise)\b", s,
        ):
            self.discard_question()
            self.retire_options()
            return result("Please ask for one cart change at a time. I haven’t changed any items.", "clarify")
        if cart_request == "review":
            # The complete literal request asks for a current quote only.
            # Existing review policy, capability generation and subsequent
            # checkout confirmation remain unchanged.
            return {"phase": "review"}
        if order_request is not None:
            self.discard_question()
            self.retire_options()
            return await self.order_request(order_request, order_focus)
        if swap and not comparative_swap(swap):
            if multi_target_replacement(swap.replacement, d.DISH, d.REST):
                self.discard_question()
                self.retire_options()
                return result(
                    "I can replace only one item at a time, from the current restaurant. "
                    "Your cart is unchanged. Choose one exact replacement, or rebuild the cart in separate steps.",
                    "clarify",
                )
            if swap.continuation:
                if isinstance(line_question, ReplacementQuestion) and line_question.stage == "dish":
                    return await self.answer_replacement(line_question, swap.replacement)
                self.discard_question()
                self.retire_options()
                return result("Which exact cart item should I replace? Say ‘swap [item] for [replacement]’.", "clarify")
            self.discard_question()
            return await self.start_named_swap(swap)
        if swap_shaped(self.text, d.DISH, d.REST) and not comparative_swap(swap):
            self.discard_question()
            self.retire_options()
            return result("Please give one exact cart item and replacement. I haven’t changed your cart.", "clarify")
        if card_question:
            # One immediate answer only. A clearly fresh explicit action or
            # browse may replace the question, but never reuse its quantity.
            fresh = bool(re.fullmatch(
                r"(?:(?:please|actually|now)\s+)*(?:add|shared)\s+(?:(?:[1-9]\d?|100)\s+)?d\d{4}(?: please)?", s,
            )) or bool(re.match(
                r"^(?:(?:please|actually|now)\s+)*(?:show|find|search|browse|suggest|recommend|list|set order limit|remember|forget|disable memory)\b", s,
            )) or preference_command(self.text)
            if comparative_swap(swap) or (fresh and not (self.current_choice_ref and self.current_choice_ref.visible_only)):
                self.discard_question()
                card_question = None
            else:
                return await self.answer_card_question(card_question)
        if isinstance(line_question, ReplacementQuestion):
            # A complete new action may retire the question; an answer must
            # never drop into ordinary Add/search selection.
            new_task = re.match(
                r"^(?:(?:please|actually|now)\s+)*(?:add|show|find|search|suggest|"
                r"list|browse|recommend|do you have|is there|what about|"
                r"review|preview|checkout|place order|track|cancel|remember|forget)\b", s,
            )
            # A pronoun-only remove/increase/decrease could refer to a proposed
            # replacement, not the existing cart item. Only a whole literal
            # budget command or explicitly named line edit starts a new task.
            from .conversation_runtime import literal_budget_route
            budget_command, _, _, _ = literal_budget_route(self.text)
            try:
                qty_edit = runtime_quantity_operation(self.text)
            except ValueError:
                qty_edit = None
            line_edit = natural_line_edit(self.text)
            edit_target = qty_edit.target if qty_edit else (
                line_edit.target if line_edit and line_edit.mode == "remove" else ""
            )
            named_edit = bool(edit_target and exact_dish_ids(edit_target, d.DISH))
            if comparative_swap(swap) or new_task or budget_command or named_edit or preference_command(self.text):
                self.discard_question()
                line_question = None
            else:
                return await self.answer_replacement(line_question, self.text)
        if not line_question and recent_swap and not swap:
            acknowledged = await self.acknowledge_recent_swap(recent_swap)
            if acknowledged:
                return acknowledged
        if not line_question and self.retired_replacement_answer():
            self.retire_options()
            return result("That earlier choice is no longer current. Ask for fresh options or a new swap, or explicitly say add for a new item.", "clarify")
        if line_question:
            selected = matching_line(line_question, s)
            if selected:
                if not await self.current_question_cart(line_question):
                    return result("The cart changed. Review it again.", "clarify")
                self.discard_question(retire=True, revoke=False)
                if isinstance(line_question, QuantityQuestion):
                    self.quantity_followup = line_question
                    self.quantity_line_id = selected.line_id
                else:
                    self.swap_answer = (line_question, selected.line_id)
                return {"phase": "discover"}
            new_action = re.match(
                r"^(?:(?:please|actually|now)\s+)*(?:add|order|get me|i want|show|find|search|suggest|"
                r"something|list|browse|recommend|do you have|is there|what about|kuchh?|dikhao|"
                r"make|increase|decrease|double|change|set|remove|swap|replace|review|"
                r"preview|checkout|place order|track|cancel|where is|remember|forget|disable memory)\b"
                r"|^(?:कुछ|दिखाओ)(?:\s|$)", s,
            )
            # An ordinal/deictic answer by itself cannot silently target
            # an unrelated displayed dish while the cart question is open.
            if not (new_action or preference_command(self.text)) or (self.current_choice_ref and not re.fullmatch(r"(?:add|order|shared) d\d{4}", s)):
                if not await self.current_question_cart(line_question):
                    return result("The cart changed. Review it again.", "clarify")
                return result("Which cart item should I change? Use its exact name or code.", "clarify")
            self.discard_question()
        if literal_edit := literal_followup_quantity(self.text):
            return await self.edit_literal_followup(literal_edit)
        if choice_error is not None:
            self.retire_options()
            return result(choice_error, "clarify")
        # Preserve the actual current server-owned display identity until
        # literal intent/reference arbitration is complete. A fresh search
        # may legitimately change the topic; it cannot re-rank a current
        # named card into an unshown dish.
        self.prior_visible = self.mem.get("result_set")
        if not self.current_choice_ref:
            if self.prior_visible and self.prior_visible.get("options"):
                try:
                    line_edit = runtime_quantity_operation(self.text)
                except ValueError:
                    line_edit = None
                natural_edit = natural_line_edit(self.text)
                requested = requested_action(self.text)
                legacy_target = cart_edit_target(self.text, requested) if requested in ("remove", "swap") else None
                if (
                    (not self.active and line_edit is not None and not line_edit.target)
                    or (natural_edit is not None and not natural_edit.target)
                    or legacy_target == ""
                ):
                    self.retire_options()
                    return result("Do you mean a displayed option or an item in your cart? Name the exact item first.", "clarify")
            self.retire_options()
        if s in (
            "review",
            "preview",
            "preview order",
            "checkout",
            "place order",
            "order now",
            "keep one",
            "review cart",
        ):
            return {"phase": "review"}
        if preference_command(self.text):
            def save_preferences(db, actor):
                u = db.scalar(
                    select(d.User).where(d.User.id == actor.id).with_for_update()
                    .execution_options(populate_existing=True)
                )
                prefs = preference_update(
                    self.text, u.preferences, (r["cuisine"] for r in d.REST.values())
                )
                if prefs is None:
                    return result("Which cuisine or spice preference should I remember or forget?", "clarify")
                u.preferences = with_memory_epoch(u.preferences, prefs)
                if prefs.get("enabled", True) is False:
                    return result(
                        "Preference memory is off. I won't use your order history or saved preferences. "
                        "Your past orders have not been deleted.", "memory",
                    )
                return result("Preferences updated. You can change these in your profile.", "memory")
            answer = self.direct_write("preferences", {"command": self.text}, save_preferences)
            if answer["result"]["kind"] == "memory":
                # Retire stale personalization choices on a preference change.
                self.retire_options()
                self.clear_history_context()
            return answer
        # One literal grammar distinguishes order, saved and browse scope
        # in both legacy and provider-backed modes. Incomplete/invalid
        # budget requests are never partially reinterpreted as cart writes.
        from .conversation_runtime import MAX_ORDER_LIMIT, literal_budget_route

        budget_command, budget_scope, budget_change, budget_amount = literal_budget_route(self.text)
        if (
            literal_limit_question is not None and not self.active
            and os.getenv("GENIE_CONVERSATION_MODE", "off") == "off"
            and not budget_command and (budget_scope is not None or budget_amount is not None)
        ):
            resumed = self.resume_literal_limit(literal_limit_question)
            if not isinstance(resumed, tuple):
                return resumed
            budget_scope, budget_change, budget_amount = resumed
            budget_command = True  # same deterministic, revision-checked limit dispatch below
        if budget_scope == "saved_profile" and (budget_command or budget_change is None):
            self.discard_question()
            return result(
                "To change your saved budget for future orders, use Profile. "
                "I haven’t changed this order’s limit.",
                "clarify",
            )
        if budget_command and budget_scope == "browse_filter":
            self.discard_question()
            return result(
                "That is a search budget, not the order limit. Tell me which food to look for and your price range.",
                "clarify",
            )
        if budget_command and budget_scope == "group_limit" and not self.cart_id:
            self.discard_question()
            return result("Open a group cart before changing its limit.", "clarify")
        if budget_command and not self.active:
            self.discard_question()
            if budget_change is None:
                return result(
                    "Is this just for this order? Specify one exact rupee limit or a relative change. To change a saved budget, use Profile.",
                    "clarify",
                )
            if budget_scope is None:
                if self.issue_literal_limit("scope"):
                    return result(
                        "Is this just for this order? Reply ‘for this order’. To change a saved budget, use Profile.",
                        "clarify",
                    )
                order_hint = f"set order limit to ₹{budget_amount}" if budget_amount is not None and budget_change == "set" else "set order limit to an exact amount"
                return result(
                    f"Is this just for this order? Say ‘{order_hint}’. "
                    "To change a saved budget, use Profile.",
                    "clarify",
                )
            if budget_amount is None:
                if budget_scope == "order_hard_cap" and self.issue_literal_limit("amount"):
                    return result("What is the exact rupee limit for this order? Reply with the amount.", "clarify")
                return result("What is the exact rupee limit for this order? Say ‘set order limit to’ and the amount.", "clarify")
            if budget_scope not in ("order_hard_cap", "group_limit"):
                return result("Specify the current order or group limit.", "clarify")
            cart = None
            if budget_scope == "group_limit" or budget_change in ("raise_by", "lower_by"):
                cart = await self.tool("view_cart", **self.scope)
                if not cart["ok"]:
                    return result(cart["message"], "blocked")
                if budget_scope == "group_limit" and not cart["group"]:
                    return result("Open a group cart before changing its limit.", "clarify")
            if budget_change in ("raise_by", "lower_by"):
                current = cart["order_limit"]
                if current is None:
                    return result(
                        "This order has no separate limit yet. Specify the exact order limit instead of a relative change.",
                        "clarify",
                    )
                limit = current + budget_amount if budget_change == "raise_by" else current - budget_amount
            else:
                limit = budget_amount
            if not 0 <= limit <= MAX_ORDER_LIMIT:
                return result("Please specify an order limit from ₹0 to ₹1,000,000.", "clarify")
            revision = cart["revision"] if cart is not None else getattr(self.admission, "cart_revision", None)
            res = await self.tool(
                "add_to_cart", operation="limit", new_limit=limit,
                expected_revision=revision, **self.scope
            )
            if res["ok"]:
                self.mem.setdefault("rules", {})["max_total"] = limit
                self.mem.pop("options_spend", None)
                return result(
                    f"This order’s chat limit is ₹{limit}. Your saved budget is unchanged.",
                    "cart",
                    cart=res,
                )
            return result(res["message"], "blocked")
        if (
            not self.active and not budget_command and budget_scope == "order_hard_cap"
            and budget_change is None and budget_amount is None
        ):
            # A legacy scope-only answer carries no admitted amount/verb.
            # Ask for the complete command instead of falling into dish search.
            self.discard_question()
            return result("Please specify the exact current order limit, for example ‘set order limit to ₹500’.", "clarify")
        if self.active and self.active["kind"] in ("quantity", "limit"):
            self.discard_question()
            decision = await self.interpret_candidate()
            if decision is None:
                if self.active["kind"] == "quantity":
                    # A failed or unsupported quantity interpretation cannot
                    # turn its next bare dish-code answer into a fresh ADD.
                    self.mem["require_explicit_dish"] = True
                    return result(
                        "I couldn’t verify that quantity change. State the full edit, for example ‘make D0001 two’.",
                        "clarify",
                    )
                return result("I couldn’t verify that change. Review your cart and specify the exact item or order limit.", "clarify")
            if isinstance(decision, QuantityQuestion):
                self.mem["require_explicit_dish"] = True
                facts = self.active.get("facts") or {}
                scope_valid = (
                    decision.actor == self.user.id
                    and decision.cart == self.admission.cart
                    and decision.revision == self.admission.cart_revision
                    and facts.get("scope_key") == self.admission.key
                    and facts.get("generation") == self.admission.generation
                    and facts.get("chat_revision") == self.admission.revision
                    and not (self.prior_visible and self.prior_visible.get("options"))
                )
                cart = await self.current_question_cart(decision) if scope_valid else None
                if not cart or {
                    (line.line_id, line.dish_id, line.name) for line in line_options(cart["items"])
                } != {
                    (line.line_id, line.dish_id, line.name) for line in decision.lines
                }:
                    self.retire_dishes([line.dish_id for line in decision.lines])
                    return result("The cart or displayed options changed. State the full quantity edit again.", "clarify")
                self.save_question(decision)
                options = ", ".join(f"{line.name} ({line.dish_id})" for line in decision.lines)
                return result(f"Which item should I change? {options}", "clarify")
            if decision.kind in ("which_budget_scope", "which_budget_amount"):
                self.mem["limit_question"] = decision.model_dump(mode="json")
                message = (
                    "Is this just for this order? Reply ‘for this order’. To change a saved budget, use Profile."
                    if decision.requested_field == "budget_scope" else "What is the rupee limit for this order?"
                )
                return result(message, "clarify")
            args = decision.commerce_args()
            if args["operation"] == "set":
                return await self.edit(args)
            res = await self.tool("add_to_cart", **args)
            if not res["ok"]:
                return result(res["message"], "blocked")
            self.mem.setdefault("rules", {})["max_total"] = args["new_limit"]
            self.mem.pop("options_spend", None)
            return result(f"This order’s chat limit is ₹{args['new_limit']}. Your saved budget is unchanged.", "cart", cart=res)
        if limits := order_constraints(self.text):
            if limits.get("max_total", 0) > 1000000:
                return result("Please specify a smaller order limit.", "clarify")
            updated = await self.tool("add_to_cart", operation="restrict", constraints=limits, **self.scope)
            if not updated["ok"]:
                return result(updated["message"], "blocked")
            self.mem["rules"] = combine(self.mem.get("rules", {}), limits)
            if updated["blockers"]:
                reasons = ", ".join(updated["blockers"])
                return result(f"Checkout blocked ({reasons}). Remove or replace conflicting items.", "blocked", cart=updated)
            return result("Order restrictions saved. Review your cart before ordering.", "cart", cart=updated)
        if choice := self.current_choice_ref:
            if (
                choice.dish_id
                and re.fullmatch(r"(?:(?:please|actually|now)\s+)*d\d{4}(?: please)?", s)
                and choice.dish_id not in (self.mem.get("result_set") or {}).get("options", [])
            ):
                if (
                    self.mem.get("require_explicit_dish")
                    or choice.dish_id in self.mem.get("retired_dish_ids", [])
                    or replay.retired_contextual_dish(self.user.id, self.admission.cart, [choice.dish_id])
                ):
                    return result("That earlier choice is no longer active. State the full edit, or say add plus the exact dish code.", "clarify")
                # A bare code for an existing line can be a response to an
                # old/other-view line-target question. Do not interpret it as
                # adding another unit after reset or in an unrelated view.
                # A deliberate explicit ADD, a current card, or a validated
                # pending line choice remains legal. Fresh bare codes for a
                # new item keep their existing behaviour.
                cart = await self.tool("view_cart", **self.scope)
                if not cart["ok"] or cart["closed"]:
                    return result("Review your cart and state the exact action first.", "clarify")
                if any(item["dish_id"] == choice.dish_id for item in cart["items"]):
                    return result("That item is already in the cart. State the full quantity edit, or say add plus the exact code.", "clarify")
                # The fresh bare-code legacy shortcut is only legal while the
                # read proving that no such line exists is still current.
                self.bare_choice_revision = cart["revision"]
            if choice.dish_id and re.match(r"^(?:add|order|shared)\s+d\d{4}", s):
                self.mem.pop("require_explicit_dish", None)
            return {"phase": "choice"}
        if self.literal_add is not None and self.literal_add.reference is None:
            # No referential authority remains. Accept a *new* complete
            # named Add only if the literal command grounds exactly one
            # SKU at the named venue (or explicitly names the exact code).
            # Never rank a repair, use a retired card, or consult the model.
            if self.prior_visible is not None:
                return result("Ask for fresh options or specify one exact dish and restaurant. I haven't changed your cart.", "clarify")
            try:
                target = ground_order(self.literal_add.command, d.DISH, d.REST)
            except GroundingError as problem:
                return result(str(problem), "clarify")
            if target.operation != Operation.ADD or target.ranked or len(target.dish_ids) != 1:
                return result("Name one exact dish variant and restaurant, or its exact menu code. I haven't changed your cart.", "clarify")
            did = next(iter(target.dish_ids))
            explicit_code = re.search(r"(?<!\w)" + re.escape(did) + r"(?!\w)", self.literal_add.command, re.IGNORECASE)
            dish = d.DISH[did]
            if not explicit_code and (
                d.REST[dish["restaurant_id"]]["name"] != target.restaurant
                or surface(target.query) not in {
                    surface(dish["name"]), surface(dish["name"].split("(")[0]),
                }
            ):
                return result("Name one exact dish variant and restaurant, or its exact menu code. I haven't changed your cart.", "clarify")
            self.fresh_literal_add = target
        return {"phase": "discover"}

    @staticmethod
    def literal_limit_claims(text):
        """Do not let the literal parser erase interrogative punctuation."""
        from .conversation_runtime import literal_budget_route
        raw = unicodedata.normalize("NFKC", text).strip()
        if not raw or "?" in raw or raw[0] in ".!।":
            return False, None, None, None
        return literal_budget_route(text)

    def literal_limit_turn(self):
        admission = self.admission
        if (
            admission is None or self.cart_id or self.active
            or os.getenv("GENIE_CONVERSATION_MODE", "off") != "off"
            or admission.owner != self.user.id or admission.cart != self.user.id
            or admission.selection is not None
        ):
            return None
        payload = replay.hash_object(
            [self.text, admission.cart] if admission.view_id is None
            else [self.text, admission.cart, admission.view_id, None]
        )
        if payload != admission.payload_fingerprint:
            return None
        return LiteralLimitTurn(
            request=admission.request, payload=payload, turn=admission.revision,
            text=self.text,
        )

    def issue_literal_limit(self, field):
        turn = self.literal_limit_turn()
        command, scope, change, amount = self.literal_limit_claims(self.text)
        if (
            turn is None or not command or change is None
            or (field == "scope" and scope is not None)
            or (field == "amount" and (scope != "order_hard_cap" or amount is not None))
        ):
            return False
        # Anchor expiration to the immutable admitted request's timestamp,
        # not a refreshable time supplied by stored question memory.
        with d.transaction(False) as db:
            origin = db.get(d.ChatRequest, turn.request)
            if (
                origin is None or origin.status != "running"
                or (origin.owner, origin.cart, origin.chat_scope, origin.generation,
                    origin.revision, origin.cart_revision, origin.payload_hash)
                != (self.admission.owner, self.admission.cart, self.admission.key,
                    self.admission.generation, turn.turn, self.admission.cart_revision, turn.payload)
                or not origin.created <= d.now() < origin.created + PENDING_TTL
            ):
                return False
            issued_at = origin.created
        question = LiteralLimitQuestion(
            actor=self.user.id, cart=self.admission.cart, revision=self.admission.cart_revision,
            scope_key=self.admission.key, generation=self.admission.generation,
            issued_at=issued_at, expires_at=issued_at + PENDING_TTL, requested_field=field, origin=turn,
        )
        self.mem["literal_limit_question"] = question.model_dump(mode="json")
        return True

    def current_literal_limit(self, raw):
        admission = self.admission
        if self.literal_limit_turn() is None:
            return None
        try:
            question = LiteralLimitQuestion.model_validate(raw)
        except ValidationError:
            return None
        if (
            (question.actor, question.cart, question.scope_key, question.generation, question.revision)
            != (admission.owner, admission.cart, admission.key, admission.generation, admission.cart_revision)
            or not question.issued_at <= d.now() < question.expires_at
        ):
            return None
        proofs = [question.origin]
        if question.scope_answer is not None:
            proofs.append(question.scope_answer)
        if proofs[-1].turn != admission.revision - 1:
            return None
        # Re-read the original completed, admitted request(s), not merely a
        # value in memory. The payload includes the exact view/selection.
        with d.transaction(False) as db:
            for index, proof in enumerate(proofs):
                payload = replay.hash_object(
                    [proof.text, admission.cart] if admission.view_id is None
                    else [proof.text, admission.cart, admission.view_id, None]
                )
                row = db.get(d.ChatRequest, proof.request)
                if (
                    payload != proof.payload or row is None or row.status != "done"
                    or (row.owner, row.cart, row.chat_scope, row.generation, row.revision,
                        row.cart_revision, row.payload_hash)
                    != (question.actor, question.cart, question.scope_key, question.generation,
                        proof.turn, question.revision, payload)
                    or not question.issued_at <= row.created < question.expires_at
                    or (index == 0 and (question.issued_at != row.created
                        or question.expires_at != row.created + PENDING_TTL))
                ):
                    return None
        return question

    def resume_literal_limit(self, raw):
        stale = result("No current order-limit question. Specify the exact order limit again.", "clarify")
        question = self.current_literal_limit(raw)
        if question is None:
            return stale
        command, scope, change, amount = self.literal_limit_claims(question.origin.text)
        if not command or change is None:
            return stale
        if question.scope_answer is not None:
            previous_command, previous_scope, previous_change, previous_amount = self.literal_limit_claims(question.scope_answer.text)
            if scope is not None or previous_command or previous_scope != "order_hard_cap" or previous_change is not None or previous_amount is not None:
                return stale
            scope = previous_scope
        new_command, new_scope, new_change, new_amount = self.literal_limit_claims(self.text)
        if new_command or new_change is not None:
            return stale
        if question.requested_field == "scope":
            if scope is not None or new_amount is not None:
                return stale
            if new_scope == "saved_profile":
                return result("To change your saved budget for future orders, use Profile. I haven’t changed this order’s limit.", "clarify")
            if new_scope != "order_hard_cap":
                return stale
            scope = new_scope
            if amount is None:
                # The only allowed progression is a literal scope-only
                # answer followed by a literal amount; original TTL holds.
                question = LiteralLimitQuestion.model_validate({
                    **question.model_dump(mode="python"), "requested_field": "amount",
                    "scope_answer": self.literal_limit_turn(),
                })
                self.mem["literal_limit_question"] = question.model_dump(mode="json")
                return result("What is the exact rupee limit for this order? Reply with the amount.", "clarify")
        elif question.requested_field == "amount":
            if scope != "order_hard_cap" or amount is not None or new_scope is not None or new_amount is None:
                return stale
            amount = new_amount
        if scope != "order_hard_cap" or amount is None:
            return stale
        return scope, change, amount

    async def edit_literal_followup(self, edit):
        """Use the ordinary cart edit fence; never reinterpret a referent as ADD."""
        self.discard_question()
        self.retire_options()
        if self.admission is None or self.admission.selection is not None:
            return result("Review your cart and name the exact item first.", "clarify")
        cart = await self.tool("view_cart", **self.scope)
        if not cart["ok"] or cart["closed"]:
            return result(cart.get("message") or "Cart unavailable.", "blocked")
        if cart["revision"] != self.admission.cart_revision:
            return result("The cart changed. Review it again.", "clarify")
        if edit.target:
            selected = [item for item in cart["items"] if line_matches_target(item, edit.target)]
        else:
            proof = self.admission.previous_cart_line
            selected = [item for item in cart["items"] if proof == (
                item["line_id"], item["dish_id"], item["quantity"],
            )]
            if len(cart["items"]) != 1:
                selected = []
        if len(selected) != 1 or not selected[0]["mine"]:
            return result("Review your cart and name the exact item you want to change.", "clarify")
        line = selected[0]
        final = edit.final_quantity(line["quantity"])
        if not 0 <= final <= 100:
            return result("Choose a quantity within the current cart count and 100-item limit. Your cart is unchanged.", "clarify")
        # As with the existing counted-removal route, zero means remove only
        # when one exact owned line and its current count have been resolved.
        return await self.edit({
            **self.scope,
            "line_id": line["line_id"],
            "operation": "remove" if final == 0 else "set",
            **({"quantity": final} if final else {}),
            "expected_revision": cart["revision"],
        })

    async def clear_personal(self, pending):
        from .commerce import clear_personal_lines

        self.discard_question()
        self.retire_options()
        if self.cart_id or not self.admission:
            return result("Only personal carts can be cleared here.", "clarify")
        original = self.text.strip()
        confirming = bool(_CLEAR_CONFIRM.fullmatch(original))
        if not confirming and not _CLEAR_START.fullmatch(original):
            return result(
                "Nothing was cleared. Say ‘clear the cart’ as a statement, then reply ‘confirm clear’.",
                "clarify",
            )
        if not confirming:
            cart = await self.tool("view_cart", **self.scope)
            if not cart["ok"] or cart.get("group") or not cart["items"]:
                return result("There are no personal items to clear.", "clarify")
            self.mem["clear_request"] = {
                "cart": cart["cart_id"], "revision": cart["revision"],
                "turn": self.admission.revision, "expires": d.now() + 90,
            }
            return result("Remove all items from your personal cart? Reply ‘confirm clear’ within 90 seconds. Your restrictions will stay.", "clarify")
        if (not isinstance(pending, dict) or pending.get("cart") != self.user.id
                or pending.get("turn") != self.admission.revision - 1
                or pending.get("revision") != self.admission.cart_revision
                or pending.get("expires", 0) <= d.now()):
            return result("No current clear request. Review the cart first.", "clarify")
        try:
            cart = self.direct_write("clear_personal_lines", {"revision": pending["revision"]},
                lambda db, actor: clear_personal_lines(db, actor, pending["revision"]))
        except d.Problem as exc:
            return result(str(exc), "blocked")
        self.mem.pop("browse_context", None)
        return result("Your cart is empty. I kept your order restrictions.", "cart", cart=cart)

    def retired_replacement_answer(self):
        retired = replay.retired_ids(self.mem.get("retired_swap_ids")) + replay.retired_ids(
            self.mem.get("retired_card_choice_ids")
        )
        # Reuse the exact answer grammar, including conversational wish/order
        # prefixes. Explicit 'add' and fresh search do not normalize to a SKU.
        phrase = replacement_answer(self.text)
        if not phrase:
            return False
        phrase, venue, valid = split_venue(phrase, d.REST)
        if not valid:
            return False
        matches = exact_dish_ids(phrase, d.DISH)
        if venue:
            matches = {did for did in matches if d.DISH[did]["restaurant_id"] == venue}
        if not matches or self.fresh_visible_replacement_choice(matches):
            return False
        if set(retired).intersection(matches):
            return True
        return replay.retired_contextual_dish(self.user.id, self.admission.cart, matches)

    def fresh_visible_replacement_choice(self, matches):
        # A new, actually shown current card may legitimately be selected
        # again. This is only a denial exemption, never write authority: the
        # existing choice path still verifies scope, cart policy and selection.
        choice = self.current_choice_ref
        shown = self.mem.get("result_set")
        if not isinstance(shown, dict) or not choice or choice.ambiguous:
            return False
        options = shown.get("options")
        if (not isinstance(options, list) or not 1 <= len(options) <= 3
                or not all(isinstance(did, str) for did in options) or len(set(options)) != len(options)):
            return False
        did = choice.dish_id
        if not did or did not in matches or did not in options:
            return False
        admitted = self.admission
        expires = shown.get("expires")
        return bool(
            admitted and admitted.owner == self.user.id and admitted.cart == (self.cart_id or self.user.id)
            and isinstance(shown.get("id"), str) and shown["id"]
            and shown.get("generation") == admitted.generation
            and shown.get("origin_revision") == admitted.revision - 1
            and shown.get("cart_revision") == admitted.cart_revision
            and type(expires) in (int, float) and expires > d.now()
            and (not admitted.selection or admitted.selection.get("result_set_id") == shown["id"])
        )

    def mark_replacement_denials(self, question):
        # Denial-only tombstone, not a selection token: explicit Add still
        # requires its own admitted action. Retain candidate codes even if the
        # view is replaced before the next answer.
        retired = [line.dish_id for line in question.lines] + list(question.candidates)
        previous = replay.retired_ids(self.mem.get("retired_swap_ids"))
        self.mem["retired_swap_ids"] = list(dict.fromkeys(previous + retired))[-100:]
        self.retire_dishes(retired)

    def save_replacement_question(self, question):
        self.mark_replacement_denials(question)
        self.save_question(question)

    async def start_named_swap(self, request):
        # A named replacement is not a browse and cannot publish Add cards.
        if clarification := self.restriction_clarification():
            self.retire_options()
            return clarification
        shown = self.mem.get("result_set") or {}
        ambiguous_reference = bool(shown.get("options") and not request.target and not request.cart_explicit)
        self.retire_options()
        self.mem.pop("browse_context", None)
        cart = await self.tool("view_cart", **self.scope)
        if not cart["ok"] or cart["closed"]:
            return result(cart.get("message") or "The cart is unavailable.", "blocked")
        if request.literal_repair and (
            self.admission is None or self.admission.selection is not None
            or cart["revision"] != self.admission.cart_revision
        ):
            return result("The cart changed. Review your cart and ask for a new replacement.", "clarify")
        owned = [item for item in cart["items"] if item["mine"]]
        if request.previous_line and (
            len(cart["items"]) != 1 or len(owned) != 1
            or self.admission.previous_cart_line != (
                owned[0]["line_id"], owned[0]["dish_id"], owned[0]["quantity"],
            )
        ):
            return result("Review your cart and name the exact item to replace. Your cart is unchanged.", "clarify")
        if request.target:
            phrase, venue, valid = split_venue(request.target, d.REST)
            ids = exact_dish_ids(phrase, d.DISH) if valid else set()
            owned = [item for item in owned if item["dish_id"] in ids and (
                not venue or d.DISH[item["dish_id"]]["restaurant_id"] == venue
            )]
        if not owned:
            return result("Which exact item of your own cart should I replace?", "clarify")
        if len(owned) > 100:
            return result("Please name one exact cart item and its replacement.", "clarify")
        if request.single_unit and (len(owned) != 1 or owned[0]["quantity"] != 1):
            # "Remove X and add Y" is a safe atomic substitute only when
            # the complete source is one item; do not silently preserve or
            # change an unrequested quantity. A fresh explicit swap can
            # express preservation of a larger line count instead.
            return result(
                "Name one exact item with quantity one, or ask me to swap a named cart item while keeping its quantity. Your cart is unchanged.",
                "clarify",
            )
        if len(owned) != 1 or ambiguous_reference:
            question = ReplacementQuestion(
                **scope_fields(self.user, cart), stage="line", lines=line_options(owned),
                replacement=request.replacement,
            )
            self.save_replacement_question(question)
            labels = "; ".join(f"{it['name']} ({it['dish_id']})" for it in owned)
            return result(f"Which cart item should I replace? {labels}. Your basket is unchanged.", "clarify")
        return await self.named_replacement(cart, owned[0], request.replacement)

    async def answer_replacement(self, question, answer):
        # The question is actor/cart/view scoped by admission; any intervening
        # cart change, reset, expiry or stale line defeats the continuation.
        self.retire_options()
        if clarification := self.restriction_clarification():
            self.discard_question()
            return clarification
        cart = await self.current_question_cart(question)
        if not cart:
            return result("The cart changed. Review it and ask for a new replacement.", "clarify")
        scoped = [item for item in cart["items"] if item["mine"] and any(
            option.line_id == item["line_id"] and option.dish_id == item["dish_id"]
            for option in question.lines
        )]
        answer = replacement_answer(answer)
        if not answer:
            return result("Please specify one exact replacement or decline. I haven't changed your cart.", "clarify")
        if question.stage == "line":
            selected = matching_line(question, answer)
            line = next((item for item in scoped if selected and item["line_id"] == selected.line_id), None)
            if not line:
                return result("Which exact cart item should I replace? Name it or its code.", "clarify")
            replacement = question.replacement
            self.discard_question()
            return await self.named_replacement(cart, line, replacement)
        if len(scoped) != 1:
            self.discard_question()
            return result("The cart item changed. Ask for a new replacement.", "clarify")
        # The answer selects only a candidate that was actually presented in
        # this scoped question. It cannot turn into a new Add.
        phrase, venue, valid = split_venue(answer.casefold().strip(" .!?"), d.REST)
        choices = exact_dish_ids(phrase, d.DISH).intersection(question.candidates)
        if venue:
            choices = {did for did in choices if d.DISH[did]["restaurant_id"] == venue}
        if not valid or len(choices) != 1:
            return result("Which exact replacement should I use? Reply ‘replace with’ and its displayed code.", "clarify")
        did = next(iter(choices))
        self.discard_question()
        return await self.named_replacement(cart, scoped[0], did, allowed={did})

    async def named_replacement(self, cart, line, phrase, *, allowed=None):
        # Read the current authoritative menu, not an untrusted description,
        # historical recommendation or re-ranked item from another venue.
        phrase, venue, valid = split_venue(phrase, d.REST)
        old = d.DISH.get(line["dish_id"])
        if not old or not valid:
            return result("Please name an exact replacement at the current restaurant.", "clarify")
        restaurant = old["restaurant_id"]
        if venue and venue != restaurant:
            return result("A replacement must be from the same restaurant. Your cart is unchanged.", "clarify")
        matches = exact_dish_ids(phrase, d.DISH)
        if allowed is not None:
            matches.intersection_update(allowed)
        matches = {did for did in matches if d.DISH[did]["restaurant_id"] == restaurant and did != line["dish_id"]}
        if not matches:
            return result("No matching different replacement at your current restaurant. Your cart is unchanged.", "no_match")
        menu = await self.tool(
            "get_menu", restaurant_id=restaurant, cart_id=cart["cart_id"],
            expected_revision=cart["revision"], quantity=line["quantity"], shared=line["shared"],
        )
        if not menu["ok"] or not menu.get("restaurant", {}).get("is_open"):
            return result(menu.get("message") or "This restaurant is closed. Your cart is unchanged.", "blocked")
        choices = []
        for dish in menu["dishes"]:
            did = dish.get("id") or dish.get("dish_id")
            if did not in matches:
                continue
            total = cart["total"] - line["subtotal"] + dish["price"] * line["quantity"]
            if total > cart["budget"] or (cart.get("order_limit") is not None and total > cart["order_limit"]):
                continue
            choices.append((did, dish["name"], dish["price"]))
        choices.sort()
        if not choices:
            return result("No eligible replacement fits the current cart restrictions and total. Your cart is unchanged.", "no_match")
        if len(choices) > 1:
            question = ReplacementQuestion(
                **scope_fields(self.user, cart), stage="dish", lines=line_options([line]),
                replacement=phrase, candidates=[did for did, _, _ in choices],
            )
            self.save_replacement_question(question)
            labels = "; ".join(f"{name} ({did}, ₹{price} each)" for did, name, price in choices)
            return result(f"Which replacement? {labels}. Reply ‘replace with’ and the exact code. I won’t add an extra item.", "clarify")
        did, _, _ = choices[0]
        self.mem["host"] = cart["host"]
        outcome = await self.edit({
            **self.scope, "operation": "swap", "line_id": line["line_id"], "dish_id": did,
            "quantity": line["quantity"], "shared": line["shared"], "expected_revision": cart["revision"],
        })
        result_cart = outcome.get("result", {}).get("cart") or {}
        if any(item["mine"] and item["line_id"] == line["line_id"] and item["dish_id"] == did
               and item["quantity"] == line["quantity"] for item in result_cart.get("items", [])):
            self.mem["recent_swap"] = {
                "actor": self.user.id, "cart": cart["cart_id"], "revision": result_cart["revision"],
                "line_id": line["line_id"], "dish_id": did, "quantity": line["quantity"],
            }
        return outcome

    async def acknowledge_recent_swap(self, recent):
        # This last-turn marker can only explain a completed replacement; it
        # never grants a write or allows a bare variant to become another Add.
        if not isinstance(recent, dict) or recent.get("actor") != self.user.id:
            return None
        old = d.DISH.get(recent.get("dish_id"))
        literal = exact_dish_ids(self.text, d.DISH)
        if not old or not any(
            surface(d.DISH[did]["name"].split("(")[0]) == surface(old["name"].split("(")[0])
            for did in literal
        ):
            return None
        self.retire_options()
        cart = await self.tool("view_cart", **self.scope)
        if not cart["ok"] or (cart["cart_id"], cart["revision"]) != (recent.get("cart"), recent.get("revision")):
            return result("The cart changed. Ask for a new replacement.", "clarify")
        line = next((item for item in cart["items"] if item["mine"] and item["line_id"] == recent.get("line_id")
                     and item["dish_id"] == recent.get("dish_id") and item["quantity"] == recent.get("quantity")), None)
        if not line:
            return result("The cart item changed. Ask for a new replacement.", "clarify")
        self.mem["recent_swap"] = recent
        if line["dish_id"] in literal:
            return result(f"Already replaced: {line['quantity']} × {line['name']}. I haven't added another item.", "cart", cart=cart)
        return result("Want to change the replacement again? Say ‘swap it for’ the exact dish.", "clarify")

    async def order_request(self, request, focus):
        if request.operation == "decline":
            self.mem.pop("order_status_context", None)
            return result("Okay. I haven’t checked or changed any order.", "declined")
        if request.operation == "clarify":
            self.mem.pop("order_status_context", None)
            return result("I haven’t cancelled anything. Ask for order status or specify the exact order you want to cancel.", "clarify")
        with d.transaction(False) as db:
            selection = select_owned_order(
                db, self.user.id, self.cart_id, request,
                focus if isinstance(focus, str) else None,
            )
        if not selection.order_id:
            # Only support a read clarification as context, never a generic
            # `yes` capability to cancel a potentially different order.
            if request.operation == "track" and selection.reason == "ambiguous":
                self.mem["order_status_context"] = True
            else:
                self.mem.pop("order_status_context", None)
            if selection.reason == "missing":
                return result("There’s no recent order to check.", "clarify")
            if selection.reason == "unavailable":
                return result("Order unavailable. Please check the exact order ID or dish.", "blocked")
            return result("Which order do you mean? Please specify its exact order ID.", "clarify")
        receipt = await self.tool(
            "cancel_order" if request.operation == "cancel" else "track_order",
            order_id=selection.order_id,
        )
        if not receipt["ok"]:
            self.mem.pop("order_status_context", None)
            return result(receipt["message"], "blocked")
        self.mem["order_status_context"] = selection.order_id
        return result(order_reply(receipt, request), "order", order=receipt)

    async def interpret_candidate(self):
        from .conversation_runtime import verified_turn
        try:
            return await verified_turn(
                self.active, self.text, self.usage,
                None if self.evaluation else self.user.id, self.active["kind"],
            )
        except Exception as exc:  # noqa: BLE001 - fail closed at interpreter boundary
            # No raw request, user details, or provider output in logs.
            log.warning("Conversation validation failed (%s)", type(exc).__name__)
            return None

    async def approval(self, state):
        question = self.question
        pending_epoch = self.mem.get("pending_personalization_epoch")
        if clarification := self.restriction_clarification():
            self.discard_question()
            self.retire_options()
            return clarification
        if not question:
            self.retire_options()
            return result("What would you like me to confirm? Let’s review the cart first.", "clarify")
        if isinstance(question, ReplacementQuestion):
            return result("Please specify the exact item or replacement code; yes alone does not replace anything.", "clarify")
        if isinstance(question, CardChoiceQuestion):
            self.discard_question()
            return result("I need an exact option, not a confirmation. Ask for fresh options first.", "clarify")
        if isinstance(question, (QuantityQuestion, SwapQuestion)):
            return result("Which cart item should I change? Use its exact name or code.", "clarify")
        if isinstance(question, ReadOffer):
            if self.s not in READ_ACCEPT:
                self.discard_question()
                return result("That was only a search offer. Tell me what to look for.", "clarify")
            if not await self.current_question_cart(question):
                return result("The cart changed. Review it again.", "clarify")
            self.personalization_epoch = pending_epoch
            self.discard_question(retire=False, revoke=False)
            return await self.continue_search(question)
        is_checkout = isinstance(question, (CheckoutFirst, CheckoutSecond))
        # Do not change existing legacy canonical affirmative semantics: the
        # additional issuance proof is for newly admitted language only.
        statement = checkout_statement(self.text)
        natural_checkout = (
            is_checkout and statement not in YES and checkout_alias(self.text) == "approve"
        )
        allowed = BUDGET_YES if isinstance(question, BudgetQuestion) else YES
        accepted = self.s in allowed
        if is_checkout:
            # Legacy canonical words still work, but a punctuation-stripped
            # question such as "yes?" is not a statement of approval.
            accepted = natural_checkout or (accepted and statement in YES)
            if natural_checkout and (
                self.admission is None or self.admission.selection is not None or self.admission.view_id is None
            ):
                accepted = False
        if not accepted:
            self.discard_question()
            return result("I haven't authorized a budget increase or order. Review the cart and confirm the exact request.", "clarify")
        if not await self.current_question_cart(question):
            return result("The cart changed. Review it again.", "clarify")
        if isinstance(question, (CheckoutFirst, CheckoutSecond)):
            with d.transaction(False) as db:
                # For new language require evidence of actual issuance in
                # this precise visible scope, not a legacy unbound token.
                valid = checkout_capability_current(
                    db, question, chat_scope=self.admission.key,
                    require_issued_scope=natural_checkout,
                )
            if not valid:
                # An unbound legacy/direct token is not this alias's quote
                # to redeem or revoke. Replay completion still retires any
                # actual capabilities issued by this visible scope.
                self.discard_question(revoke=not natural_checkout)
                return result("That confirmation is no longer valid. Review this cart again.", "clarify")
        if isinstance(question, BudgetQuestion):
            with d.transaction(False) as db:
                valid = budget_capability_current(db, question, chat_scope=self.admission.key)
            if not valid:
                self.discard_question()
                return result("That budget approval is no longer current. Review this cart again.", "clarify")
        self.personalization_epoch = pending_epoch
        try:
            self.bind_personalized_action()
        except d.Problem as problem:
            self.personalization_epoch = None
            self.discard_question()
            return result(str(problem), "clarify")
        self.discard_question(retire=False, revoke=False)
        if isinstance(question, BudgetQuestion):
            updated = await self.edit(question.args.model_dump(exclude_none=True))
            self.revoke_question(question.model_dump(mode="json"))
            return updated
        payload = {"confirmation_id": question.confirmation_id}
        if isinstance(question, CheckoutSecond):
            payload["second_confirmation_id"] = question.second_confirmation_id
        answer = await self.tool("place_order", **payload, request_id=self.request_id)
        if answer.get("second_confirmation_id"):
            self.save_question(CheckoutSecond(
                actor=question.actor, cart=question.cart, revision=question.revision,
                expires_at=answer["expires_at"], confirmation_id=question.confirmation_id,
                second_confirmation_id=answer["second_confirmation_id"], total=answer["total"],
            ))
            return result(
                f"This order is over ₹2,000. Confirm once more to place it for ₹{answer['total']}?",
                "second",
                total=answer["total"],
            )
        if not answer["ok"]:
            self.revoke_question(question.model_dump(mode="json"))
            return result(answer["message"], "blocked")
        self.mem.clear()
        self.mem["order"] = answer["order_id"]
        self.mem["order_status_context"] = answer["order_id"]
        return result(f"Order placed for ₹{answer['total']}. I’ll show delivery updates here.", "order", order=answer)

    async def review(self, state=None):
        self.discard_question()
        self.retire_options()
        if clarification := self.restriction_clarification():
            return clarification
        if self.mem.get("rules", {}).get("allergens"):
            cart = await self.tool("view_cart", **self.scope)
            if not cart["ok"]:
                return result(cart["message"], "blocked")
            if cart["host"] and "ALLERGEN" in cart["blockers"]:
                return result("This cart contains an item that conflicts with an allergy. Remove it before reviewing.", "blocked")
        try:
            self.bind_personalized_action()
        except d.Problem as problem:
            self.personalization_epoch = None
            return result(str(problem), "clarify")
        quote = await self.tool("preview_order", **self.scope)
        if not quote["ok"]:
            return result(quote["message"], "blocked")
        self.save_question(CheckoutFirst(
            **{**scope_fields(self.user, quote), "expires_at": quote["expires_at"]},
            confirmation_id=quote.pop("confirmation_id"), total=quote["total"],
        ))
        return result(
            f"{quote['restaurant']} · {quote['eta_minutes']} min · {quote['destination'].strip()}. Place this order for ₹{quote['total']}?",
            "preview",
            cart=quote,
        )

    async def edit(self, args):
        operation = args.get("operation", "add")
        if operation != "remove":
            if clarification := self.restriction_clarification():
                return clarification
            # Check the requested line early. Commerce also enforces every
            # member's declarations across the entire cart at checkout.
            allergens = set(self.mem.get("rules", {}).get("allergens", []))
            dish_id = args.get("dish_id")
            if allergens and operation == "set":
                cart = await self.tool("view_cart", **self.scope)
                if not cart["ok"]:
                    return result(cart["message"], "blocked")
                line = next(
                    (x for x in cart["items"] if x["mine"] and x["line_id"] == args.get("line_id")),
                    None,
                )
                if line:
                    dish_id = line["dish_id"]
            dish = d.DISH.get(dish_id)
            if dish and allergens.intersection(dish["allergens"]):
                return result("This item conflicts with an allergy.", "blocked")
        try:
            self.bind_personalized_action()
        except d.Problem as problem:
            self.personalization_epoch = None
            return result(str(problem), "clarify")
        data = await self.tool("add_to_cart", **args)
        if data["ok"]:
            self.discard_question()
            if (
                not data["host"] or not data["items"]
                or (operation == "remove" and (
                    self.mem.get("unverified_restrictions")
                    or {"ALLERGEN", "UNVERIFIED_ALLERGEN"}.intersection(data["blockers"])
                ))
            ):
                return result("I updated the cart.", "cart", cart=data)
            return await self.review()
        if data.get("budget_challenge"):
            self.discard_question()
            cart = await self.tool("view_cart", **self.scope)
            if not cart["ok"]:
                return result(cart["message"], "blocked")
            edit = CartEdit.model_validate({
                **args, "budget_approval": data["budget_challenge"],
                "expected_revision": cart["revision"],
            })
            self.save_question(BudgetQuestion(
                **scope_fields(self.user, cart), args=edit,
                total=data["proposed_total"], limit=data["limit"],
            ))
            return result(
                f"That would cost ₹{data['proposed_total']}, above ₹{data['limit']}. Raise the limit for this order only?",
                "budget",
            )
        if data["code"] == "BUDGET":
            if operation == "swap":
                return result("That replacement exceeds your current budget. Your cart is unchanged.", "blocked")
            task = BrowseFrame.load(self.mem.get("browse_context"))
            if self.personalization_epoch is not None and task and task.history_mode:
                return result("That historical choice no longer fits the current cart budget. Your basket is unchanged.", "blocked")
            limit = data.get("limit")
            if limit is None:
                return result(
                    f"That would cost ₹{data.get('proposed_total', 'more')}. I kept your cart unchanged.",
                    "blocked",
                )
            cart = await self.tool("view_cart", **self.scope)
            if not cart["ok"]:
                return result(cart["message"], "blocked")
            available = max(0, min(limit, cart["budget"]) - cart["total"])
            last = self.mem.get("last_search", {})
            self.save_question(ReadOffer(
                **scope_fields(self.user, cart), purpose="additional", limit=limit, available=available,
                quantity=1, allow_other_dish=True, query=last.get("query", ""),
                cuisine=last.get("cuisine", ""), restaurant=cart["restaurant"] or last.get("restaurant", ""),
                min_spice=last.get("min_spice"), max_spice=last.get("max_spice"),
            ))
            return result(
                f"That would cost ₹{data['proposed_total']}, above the ₹{limit} limit. I kept your cart unchanged. "
                f"₹{available} remains for an additional item. Should I look within that amount?",
                "blocked",
            )
        return result(data["message"], "blocked")

    async def choice(self, state):
        # Use 2A's typed, user-grounded reference grammar; token validation
        # from 3A narrows the exact result-set authority, never replaces it.
        choice = self.current_choice_ref
        if choice is None or choice.ambiguous:
            return result("Which exact displayed dish would you like? Name its variant, restaurant or option number.", "clarify")
        selected = self.admission.selection
        question = self.card_choice_source
        shown = question.proof.model_dump(mode="json") if question else (self.mem.get("result_set") or {})
        options = shown.get("options", [])
        if (
            choice.requires_unique and choice.visible_only
            and not choice.shared and not choice.read_only and len(options) > 1 and question is None
        ):
            count = choice.quantity if choice.quantity is not None else shown.get("quantity")
            if type(count) is not int or not 1 <= count <= 100:
                return result("These options no longer have a valid quantity. Ask for fresh suggestions.", "clarify")
            return await self.ask_card_choice(shown, count)
        if choice.dish_id:
            did = choice.dish_id
            if did not in d.DISH:
                return result("I couldn't find that menu item. Please check its code.", "clarify")
            from_result = bool(selected["result_set_id"]) if selected else did in options
        else:
            idx = choice.index
            if (
                idx is None or not options or not -len(options) <= idx < len(options)
                or (choice.requires_two and len(options) != 2)
                or (choice.requires_unique and len(options) != 1)
            ):
                return result("Which exact displayed option do you mean? Say its name or option number.", "clarify")
            did, from_result = options[idx], True
        if choice.visible_only and not from_result:
            return result("I don't have a current displayed option for that reference. Ask for fresh suggestions.", "clarify")
        if from_result and (
            shown.get("generation") != self.admission.generation
            or shown.get("origin_revision") != self.admission.revision - (2 if question else 1)
            or shown.get("expires", 0) <= d.now()
            or did not in options
        ):
            return result("These options have expired. Ask for fresh suggestions.", "clarify")
        epoch = shown.get("personalization_epoch") if from_result else None
        if epoch is not None:
            if not self.personalization_current(epoch):
                self.retire_options()
                return result("Preference memory changed. Ask for fresh options.", "clarify")
            self.personalization_epoch = epoch
        rules = self.mem.get("rules", {})
        spend = shown.get("spend") if from_result else None
        displayed_quantity = shown.get("quantity", 1) if from_result else 1
        quantity = choice.quantity if choice.quantity is not None else displayed_quantity
        host = self.mem.get("host")
        if spend is not None:
            rules = combine(rules, {"max_total": spend})
        if from_result:
            origin = BrowseFrame.load(shown.get("frame")) if shown.get("frame") else BrowseFrame(quantity=displayed_quantity, spend=spend)
            if origin is None or origin.quantity != displayed_quantity:
                return result("These options no longer have a valid quantity or filter. Ask for fresh suggestions.", "clarify")
            if origin.history_mode:
                with d.transaction(False) as db:
                    history = load_owned_history(db, self.user.id)
                query = query_from_task(origin)
                if not history.enabled or epoch is None or not memory_epoch_matches(history.preferences, epoch) or not history.permits(did, query):
                    self.retire_options()
                    return result("That historical choice is no longer available. Ask for fresh options.", "clarify")
            cart = await self.tool("view_cart", **self.scope)
            if not cart["ok"] or cart["closed"] or cart["revision"] != shown["cart_revision"]:
                return result("The cart changed. Review it again.", "clarify")
            host = cart["host"]
            dish = d.DISH[did]
            rid = dish["restaurant_id"]
            if (
                (origin.city and origin.city.casefold() != self.user.profile["city"].casefold())
                or (origin.restaurant_id and origin.restaurant_id != rid)
                or (origin.restaurant and d.REST[rid]["name"].casefold() != origin.restaurant.casefold())
                or origin.excluded_restaurant == rid
                or (origin.dish_type is not None and dish["veg_type"] != origin.dish_type)
                or (origin.excluded_dish and (origin.excluded_dish.casefold() == did.casefold() or all(
                    word in surface(dish["name"]) for word in surface(origin.excluded_dish).split()
                )))
            ):
                return result("That item no longer fits the requested location or dish filters. Ask for fresh options.", "clarify")
            money = origin.money or (MoneyRange(maximum=spend) if spend is not None else None)
            lower, upper = candidate_unit_bounds(
                money, quantity, cap=rules.get("max_total"),
                basket_total=cart["total"], basket_budget=cart["budget"], add_on=origin.add_on,
            )
            if (lower is not None and dish["price"] < lower) or (upper is not None and dish["price"] > upper):
                if choice.quantity is not None and quantity != displayed_quantity:
                    return result(
                        f"{dish['name']} is ₹{dish['price']} each; {quantity} costs ₹{dish['price'] * quantity}. "
                        "That quantity conflicts with your current price or budget limit. Change the quantity or filter explicitly; your cart is unchanged.",
                        "clarify",
                    )
                return result("The selected item no longer fits the price and quantity shown. Ask for fresh options.", "blocked")
            if origin.rating_pending or (origin.exclude_cheapest and (
                origin.excluded_cheapest_price is None or dish["price"] <= origin.excluded_cheapest_price
            )):
                return result("That choice does not fit the rating or price preference shown. Ask for fresh options.", "clarify")
            # Recheck live catalogue availability, actual delivery ETA,
            # dietary policy and exact typed filters from the shown frame.
            menu = await self.tool(
                "get_menu", restaurant_id=rid,
                query=origin.query, cuisine=origin.cuisine or None, query_scope="dish",
                diet=origin.diet, dish_type=origin.dish_type, max_eta=origin.minutes,
                min_spice=origin.min_spice, max_spice=origin.max_spice,
                min_dish_rating=origin.min_dish_rating, min_price=lower, max_price=upper,
                cart_id=cart["cart_id"], expected_revision=shown["cart_revision"],
                quantity=quantity, shared=choice.shared,
            )
            if not menu["ok"] or not menu["restaurant"]["is_open"] or did not in {x["id"] for x in menu["dishes"]}:
                return result(menu.get("message") or "That selected item no longer matches the current filters. Ask for fresh options.", "blocked")
            if origin.min_restaurant_rating is not None and menu["restaurant"]["rating"] < origin.min_restaurant_rating:
                return result("That restaurant no longer matches your rating filter. Ask for fresh options.", "blocked")
            if choice.read_only:
                # Answer about one visible card using the same scoped live
                # menu checks. Returning it as a new one-card display creates
                # fresh read-only provenance, not an ADD or checkout receipt.
                row = next(x for x in menu["dishes"] if x["id"] == did)
                entry = {**row, "restaurant": menu["restaurant"]["name"],
                         "cuisine": menu["restaurant"]["cuisine"],
                         "restaurant_rating": menu["restaurant"]["rating"], "why": []}
                self.mem.update(
                    options=[did], quantity=displayed_quantity,
                    options_revision=cart["revision"], options_spend=spend,
                    browse_context=origin.with_results([entry]).model_dump(),
                )
                return result(
                    f"{entry['name']} from {entry['restaurant']} is ₹{entry['price']} each.",
                    "options", options=[entry],
                )
            if host:
                rules = combine(rules, {"diet": origin.diet, "max_eta": origin.minutes})
        if spend is not None:
            self.mem["rules"] = combine(self.mem.get("rules", {}), {"max_total": spend})
        args = {
            **self.scope,
            "dish_id": did,
            "quantity": quantity,
            "constraints": rules if host else None,
            "shared": choice.shared,
        }
        if from_result:
            args["expected_revision"] = shown["cart_revision"]
        elif self.bare_choice_revision is not None:
            args["expected_revision"] = self.bare_choice_revision
        # Single presentation: retain 2B retired bare-ID safety, and retire
        # the visible result token together with the actual option IDs.
        self.retire_options()
        return await self.edit(args)

    async def continue_search(self, request):
        # This is the immutable, scoped 2B read offer. Use its own task
        # snapshot, never a later conversation's mutable browse frame.
        additional = request.purpose == "additional"
        task = request.browse_task or BrowseFrame(
            query=request.query,
            cuisine=request.cuisine or "",
            restaurant=request.restaurant or "",
            quantity=request.quantity,
            spend=request.browse_spend,
            min_spice=request.min_spice,
            max_spice=request.max_spice,
            money=MoneyRange(maximum=request.browse_spend) if request.browse_spend is not None else None,
        )
        rules = combine(
            self.mem.get("rules", {}),
            {"max_total": request.limit if additional else task.spend, "diet": task.diet, "max_eta": task.minutes},
        )
        whole_cap = rules.get("max_total")
        quantity = request.quantity
        cart = await self.tool("view_cart", **self.scope)
        if not cart["ok"]:
            return result(cart["message"], "blocked")
        if (cart["cart_id"], cart["revision"]) != (request.cart, request.revision):
            return result("The cart changed. Review it again.", "clarify")
        self.mem["host"] = cart["host"]
        # The current typed read offer is authoritative. Record its actual
        # route (including early empty outcomes) for the detached observer;
        # do not infer it later from a previously pending question.
        if (shadow := getattr(self.admission, "shadow", None)) is not None:
            shadow["read_offer"] = {
                "read_purpose": request.purpose,
                "read_limit": whole_cap if additional else request.limit,
                "read_browse_spend": request.browse_spend,
                "read_quantity": quantity,
                "read_allow_other_dish": request.allow_other_dish,
            }
        if task.topic_status == "unavailable":
            self.mem["browse_context"] = task.with_results([]).model_dump()
            return result("I couldn't find that kind of food or drink in the catalogue. Which topic or filter should change?", "no_match")
        if task.history_mode:
            self.mem["browse_context"] = task.with_results([]).model_dump()
            return result("I couldn’t find a matching previous favourite. Which filter should I change?", "no_match")
        if task.city and task.city.casefold() != self.user.profile["city"].casefold():
            return result("Your delivery city doesn't match this browse task. Change the delivery city separately.", "clarify")
        remaining = max(0, cart["budget"] - cart["total"])
        if additional:
            remaining = min(request.available, remaining)
        shadow = getattr(self.admission, "shadow", None)
        if shadow is not None:
            shadow["read_offer"] = {
                "read_purpose": request.purpose,
                "read_limit": whole_cap if additional else request.limit,
                "read_available": remaining if additional else request.available,
                "read_browse_spend": request.browse_spend,
                "read_quantity": quantity,
                "read_allow_other_dish": request.allow_other_dish,
            }
        money = MoneyRange(maximum=remaining, scope="remaining") if additional else task.money
        add_on = additional or task.add_on
        scope_budget = min(cart["budget"], cart["total"] + remaining) if add_on else cart["budget"]
        lo, hi = candidate_unit_bounds(
            money, quantity, cap=whole_cap, basket_total=cart["total"],
            basket_budget=scope_budget, add_on=add_on,
        )
        if hi is not None and (hi < 0 or (lo is not None and lo > hi)):
            return result("No item fits those price limits. Your cart and limit are unchanged.", "no_match")
        named = task.restaurant or request.restaurant
        if add_on and cart["restaurant"]:
            if named and named.casefold() != cart["restaurant"].casefold():
                return result("Your cart is from another restaurant. Choose a dish there or ask to replace the basket.", "clarify")
            named = cart["restaurant"]
        filters = {
            "query": task.query or request.query,
            "cuisine": task.cuisine or None,
            "query_scope": "dish",
            "diet": rules.get("diet"),
            "dish_type": task.dish_type,
            "allergens": rules.get("allergens"),
            "max_eta": rules.get("max_eta"),
            "min_price": lo,
            "max_price": hi,
            "min_spice": task.min_spice if task.min_spice is not None else request.min_spice,
            "max_spice": task.max_spice if task.max_spice is not None else request.max_spice,
            "min_dish_rating": task.min_dish_rating,
            "cart_id": cart["cart_id"],
            "expected_revision": cart["revision"],
            "quantity": quantity,
        }

        async def gather(query):
            floor = None
            if named:
                restaurants = [
                    r for r in d.REST.values() if r["name"].casefold() == named.casefold()
                ]
            else:
                search_args = {**filters, "query": query, "min_rating": task.min_restaurant_rating}
                if task.exclude_cheapest:
                    search_args["limit"] = 30
                found = await self.tool("search_restaurants", **search_args)
                if not found["ok"]:
                    raise d.Problem(found["code"], found["message"])
                restaurants = found["restaurants"]
                if task.exclude_cheapest and (
                    found.get("next_offset") is not None or found.get("count") != len(restaurants)
                ):
                    raise ValueError("Narrow the restaurant or price range so I can compare all eligible prices.")
            restaurants = [x for x in restaurants if x["id"] != task.excluded_restaurant]
            if task.exclude_cheapest and not named:
                floor, restaurants = cheapest_matches(restaurants, d.DISH, excluded=task.excluded_dish)
            rows = []
            seen = set()
            for r in restaurants[:4]:
                menu = await self.tool("get_menu", restaurant_id=r["id"], **{**filters, "query": query})
                if not menu["ok"]:
                    raise d.Problem(menu["code"], menu["message"])
                if not menu["restaurant"]["is_open"]:
                    continue
                if task.min_restaurant_rating is not None and menu["restaurant"]["rating"] < task.min_restaurant_rating:
                    continue
                for dish in menu["dishes"]:
                    if (lo is not None and dish["price"] < lo) or (hi is not None and dish["price"] > hi):
                        continue
                    if task.dish_type is not None and dish["veg_type"] != task.dish_type:
                        continue
                    if task.min_dish_rating is not None and dish["rating"] < task.min_dish_rating:
                        continue
                    if task.excluded_dish and (task.excluded_dish.casefold() == dish["id"].casefold() or all(word in surface(dish["name"]) for word in surface(task.excluded_dish).split())):
                        continue
                    if task.exclude_cheapest and floor is not None and dish["price"] <= floor:
                        continue
                    # For one named menu, evaluate its full eligible list before
                    # removing the lowest-price ties. Don't deduplicate first.
                    if not (task.exclude_cheapest and named):
                        if dish["name"] in seen:
                            continue
                        seen.add(dish["name"])
                    rows.append({
                        **dish,
                        "restaurant": menu["restaurant"]["name"],
                        "cuisine": menu["restaurant"]["cuisine"],
                        "restaurant_rating": menu["restaurant"]["rating"],
                    })
                if len(rows) >= 3 and not (task.exclude_cheapest and named):
                    break
            if task.exclude_cheapest and named:
                floor, rows = remove_cheapest(rows)
                seen = set()
                distinct = []
                for row in rows:
                    if row["name"] not in seen:
                        seen.add(row["name"])
                        distinct.append(row)
                rows = distinct
            return rows[:3], floor

        query = filters["query"]
        try:
            rows, floor = await gather(query)
            if not rows and query and request.allow_other_dish and not (
                task.exclude_cheapest or task.min_dish_rating is not None or task.min_restaurant_rating is not None
            ):
                query = ""
                rows, floor = await gather(query)
        except d.Problem as problem:
            self.retire_options()
            return result(str(problem), "blocked")
        except ValueError as error:
            self.retire_options()
            return result(str(error), "clarify")
        previous = self.mem.get("last_search", {})
        frame = task.model_copy(update={
            "query": query, "restaurant": named or "",
            "restaurant_id": next((rid for rid, r in d.REST.items() if r["name"] == named), None),
            "quantity": quantity, "spend": whole_cap,
            "money": money, "add_on": add_on,
            "excluded_cheapest_price": floor,
            "language": previous.get("language", task.language),
        }).with_results(rows)
        self.mem["browse_context"] = frame.model_dump()
        self.mem["last_search"] = {**previous, "query": query}
        if not rows:
            self.retire_options()
            message = (
                f"No additional item fits within the remaining ₹{remaining}. Your cart and limit are unchanged."
                if additional else "I still couldn’t find a matching option in your city under these restrictions. Would you like to change a filter?"
            )
            return result(message, "no_match")
        sky = await weather(d.REST[rows[0]["restaurant_id"]]["city"])
        latest = await self.tool("view_cart", **self.scope)
        if not latest["ok"] or latest["closed"] or latest["revision"] != cart["revision"]:
            self.retire_options()
            return result(latest.get("message") or "The cart changed. Review it again.", "blocked")
        for entry in rows:
            entry["why"] = []
        self.mem.update(
            options=[x["id"] for x in rows], quantity=quantity,
            options_revision=cart["revision"], options_spend=frame.spend,
        )
        if additional:
            msg = f"These are possible additions within the remaining ₹{remaining}. Which would you like?"
        else:
            msg = "Yeh options kaise hain?" if frame.language == "hi" else "Here’s what I found. Which would you like?"
        if frame.exclude_cheapest and floor is not None and not additional:
            msg = f"I excluded the lowest eligible listed price of ₹{floor} per item. Which of these would you like?"
        return result(msg, "options", options=rows, weather=sky)

    async def discover(self, state):
        self.retire_options()
        raw_frame = self.mem.pop("browse_context", None)
        frame = BrowseFrame.load(raw_frame)
        frame_epoch = self.mem.pop("browse_personalization_epoch", None)
        if requested_action(self.s) != "remove" and (clarification := self.restriction_clarification()):
            return clarification
        source = self.swap_answer[0].text if self.swap_answer else (
            self.literal_add.command if self.fresh_literal_add is not None else self.text
        )
        if self.fresh_literal_add is not None and raw_frame is not None and frame is None:
            return result("Ask for fresh options first. I couldn't verify the earlier filters.", "clarify")
        if self.fresh_literal_add is not None and frame and (
            frame.money is not None or frame.spend is not None or frame.quantity != 1
            or frame.add_on or frame.diet or frame.dish_type or frame.cuisine or frame.city or frame.minutes is not None
            or frame.min_spice is not None or frame.max_spice is not None
            or frame.min_dish_rating is not None or frame.min_restaurant_rating is not None
            or frame.rating_pending or frame.exclude_cheapest or frame.excluded_restaurant
            or frame.excluded_dish or frame.history_mode or frame.exclude_last
        ):
            self.mem["browse_context"] = frame.model_dump()
            if frame_epoch is not None:
                self.mem["browse_personalization_epoch"] = frame_epoch
            return result("Your earlier filters are still relevant. Ask for fresh options with those filters before adding this dish.", "clarify")
        # Natural-language discovery/selection is currently private by default.
        # Do not promise a shared-compatible recommendation then lose sharing
        # scope on a refinement or a later "add it"; the explicit group menu
        # toggle and exact shared dish ID already have a typed shared flag.
        if (
            self.cart_id
            and requested_action(source) != "remove"
            and group_browse_scope(source) == "shared_or_uncertain"
        ):
            scoped = await self.tool("view_cart", **self.scope)
            if not scoped["ok"]:
                return result(scoped["message"], "blocked")
            if scoped["group"]:
                return result(
                    "For shared dishes, open Group order, enable 'Use Add buttons for shared dishes', "
                    "then Explore menus to see options filtered for the whole group.",
                    "clarify",
                )
        followup = None
        browse_task = None
        history_request = None
        history_order = None
        repeat_last = False
        with d.transaction(False) as db:
            history = load_owned_history(db, self.user.id)
        try:
            if self.swap_answer:
                ai = self.swap_answer[0].intent.model_copy(deep=True)
            elif self.quantity_followup:
                # Pending cart-target clarification remains owned by the
                # action resolver; do not reinterpret it as a browse.
                # The selected owned line and exact quantity are already
                # bound by the pending question; no provider can reinterpret
                # its target answer into another operation.
                ai = parse(source, Intent())
            else:
                full = os.getenv("GENIE_CONVERSATION_MODE") == "full"
                if full:
                    from .conversation_runtime import route_search
                    resolution = route_search(frame, source, None, self.usage)
                else:
                    resolution = resolve_browse(frame, source)
                if resolution.kind == "ack":
                    if frame:
                        self.mem["browse_context"] = frame.model_dump()
                        if frame_epoch is not None:
                            self.mem["browse_personalization_epoch"] = frame_epoch
                    return result(resolution.message, "clarify")
                price = parse_money(source)
                explicit_history = history_query(price.residue if price.money and price.residue else source)
                history_request = query_from_task(resolution.task) or explicit_history
                if history_request and explicit_history and explicit_history.excluded_dish and not history_request.excluded_dish:
                    history_request = HistoryQuery(history_request.mode, history_request.restaurant_id, history_request.excluded_restaurant,
                                                   explicit_history.excluded_dish, history_request.exclude_last)
                if full and self.usage.get("conversation_path") == "catalogue_constraints":
                    # Model guesses cannot broaden exclusions or replace an absent dish.
                    pass
                elif self.active and self.active["kind"] == "read" and history_request is None and self.fresh_literal_add is None:
                    resolution = await self.interpret_candidate() or resolution
                elif self.live and history_request is None and self.fresh_literal_add is None:
                    kwargs = {"user_id": None if self.evaluation else self.user.id}
                    if frame and resolution.kind in ("refinement", "cheaper", "ambiguous"):
                        kwargs["browse_context"] = frame.model_context()
                    inferred = await model_intent(self.text, self.usage, **kwargs)
                    # Use only a bounded, evidence-grounded semantic read
                    # proposal. resolve_browse independently recomputes all
                    # explicit filter slots; cart authorization stays typed.
                    resolution = (route_search(frame, source, inferred, self.usage)
                                  if full else resolve_browse(frame, source, inferred))
                if resolution.kind == "ambiguous":
                    if resolution.task:
                        self.mem["browse_context"] = resolution.task.model_dump()
                        if frame_epoch is not None:
                            self.mem["browse_personalization_epoch"] = frame_epoch
                    return result(resolution.message, "clarify")
                ai = resolution.intent
                browse_task = resolution.task
                if resolution.kind in ("refinement", "cheaper"):
                    followup = resolution.kind
                if browse_task:
                    self.mem["browse_context"] = browse_task.model_dump()
                    if browse_task.city and browse_task.city.casefold() != self.user.profile["city"].casefold():
                        requested = browse_task.city
                        return result(
                            f"Your delivery profile is set to {self.user.profile['city']}. "
                            f"To see orderable options in {requested}, change your delivery city separately. "
                            "I haven't changed your profile or cart.", "clarify",
                        )
                    if history_request and browse_task.restaurant and not browse_task.restaurant_id:
                        return result(f"I couldn't find the restaurant {browse_task.restaurant}. Please check its exact name.", "clarify")
                if history_request:
                    if not history.enabled:
                        self.clear_history_context()
                        return result("Preference memory is off. I can show general options without using order history.", "clarify")
                    self.personalization_epoch = memory_epoch(history.preferences)
                    if browse_task:
                        browse_task = browse_task.model_copy(update={"history_mode": history_request.mode,
                            "restaurant_id": history_request.restaurant_id, "excluded_restaurant": history_request.excluded_restaurant,
                            "excluded_dish": history_request.excluded_dish, "exclude_last": history_request.exclude_last})
                        self.mem["browse_context"] = browse_task.model_dump()
                        self.mem["browse_personalization_epoch"] = self.personalization_epoch
                    history_order = history.latest_for(history_request)
                    repeat_last = history_request.mode == "last" and explicit_last_reorder(source)
                    if history_request.mode != "untried" and not history.tried:
                        return result(f"I don’t have a personal delivered favourite in {HISTORY_WINDOW}. What should we try?", "clarify")
                    if history_request.mode == "last" and (not history_order or not history_order.complete):
                        return result("I can't verify the complete last personal order. Please choose an exact dish.", "clarify")
                    if repeat_last and (len(history_order.quantities) != 1 or any(q > 100 for q in history_order.quantities.values())):
                        return result("Your last personal order had multiple items or an unsupported quantity. Which exact item should I add?", "clarify")
                    ai.restaurant = d.REST[history_request.restaurant_id]["name"] if history_request.restaurant_id else ""
                    if history_request.excluded_dish and ai.query and ai.query.casefold() in history_request.excluded_dish:
                        ai.query = ""
                    if repeat_last:
                        ai.mode, ai.query = "order", ""
                        ai.quantity = next(iter(history_order.quantities.values()))
                    elif ai.mode == "clarify" and browse_task and not ai.clarify_message:
                        ai.mode = "search"
            # Only user-grounded, typed parameters may trigger a cart write.
            # Keep semantic inference for discovery, never for authorization.
            editing = runtime_quantity_operation(source)
            natural_edit = natural_line_edit(source)
            target_order = None
            # A known unsupported category/name may coincide with a partial
            # name match in the catalogue. Never substitute it. Continue
            # through the normal scoped no-match/offer path.
            allowed_dishes = frozenset() if browse_task and browse_task.topic_status == "unavailable" else None
            category_browse = False
            grounded_alternative = (
                ai.mode == "search" and editing is None and not self.quantity_followup
                and browse_task and browse_task.excluded_dish and explicit_excluded_alternative(source)
            )
            if negative_action(source) and not grounded_alternative and not (history_request and history_request.mode == "untried" and ai.mode == "search") and not re.search(r"\b(?:show|find|suggest|list|options)\b", source.casefold()):
                return result("Okay, I won't change your cart. What would you like instead?", "clarify")
            if quantity_like(source) and editing is None and requested_action(source) == "quantity":
                return result("Please specify the item and a whole quantity to change.", "clarify")
            if ai.mode in ("order", "quantity", "swap", "remove") or editing or self.quantity_followup:
                # A deterministic interpretation preserves explicit restrictions
                # while discarding model-invented quantities, limits and targets.
                ai = parse(source, Intent())
                if ai.mode == "quantity" and editing:
                    ai.quantity = editing.amount
                if history_request:
                    ai.restaurant = d.REST[history_request.restaurant_id]["name"] if history_request.restaurant_id else ""
                    if repeat_last:
                        ai.mode, ai.query = "order", ""
                        ai.quantity = next(iter(history_order.quantities.values()))
            if ai.mode == "search" and browse_task is None and (not followup or not frame):
                # Quantities and prices are later consumed by explicit
                # selection. Never let a model-created quantity/cap turn a
                # read-only recommendation into a different basket.
                literal = parse(source, Intent())
                ai.quantity = literal.quantity
                if literal.spend is not None:
                    ai.spend = literal.spend
                elif frame and (ai.query, ai.cuisine, ai.restaurant) == (
                    frame.query, frame.cuisine, frame.restaurant
                ):
                    ai.spend = frame.spend
                else:
                    ai.spend = None
            if ai.mode == "order":
                category_browse = category_only_order(source, ai.cuisine)
            if ai.mode == "order" and (
                restaurant_only_order(source, ai.restaurant) or category_browse
            ):
                ai.mode = "search"
                ai.query = ""
                ai.spend = order_spend(source)
                interpreted = resolve_browse(frame, re.sub(r"^(?:please\s+)?order\b", "show", source, flags=re.IGNORECASE))
                if interpreted.task and interpreted.kind not in ("ambiguous", "ack", "action"):
                    browse_task = interpreted.task
                    self.mem["browse_context"] = browse_task.model_dump()
                    ai = interpreted.intent
            elif ai.mode == "order" and repeat_last:
                allowed_dishes = frozenset(history_order.quantities)
            elif ai.mode == "order":
                target_order = ground_order(source, d.DISH, d.REST)
                if self.fresh_literal_add is not None and target_order != self.fresh_literal_add:
                    return result("Please state one exact Add again. I haven't changed your cart.", "clarify")
                ai.query = target_order.query
                ai.restaurant = target_order.restaurant
                ai.quantity = target_order.quantity
                ai.spend = target_order.spend
                allowed_dishes = target_order.dish_ids if not target_order.ranked else None
                if (
                    target_order.operation == Operation.ADD and allowed_dishes and self.prior_visible
                    and any(
                        target_order.query in {
                            surface(d.DISH[did]["name"]),
                            surface(d.DISH[did]["name"].split("(")[0]),
                        }
                        for did in set(self.prior_visible.get("options", [])).intersection(allowed_dishes)
                    )
                ):
                    return result(
                        "That dish matches your displayed options. Please choose its exact card or code and quantity, "
                        "or ask for fresh options with the new filters. I haven't changed your cart.",
                        "clarify",
                    )
                if not ai.restaurant and allowed_dishes and len(allowed_dishes) == 1:
                    exact_dish = next(iter(allowed_dishes))
                    if re.search(r"(?<!\w)" + re.escape(exact_dish) + r"(?!\w)", source, re.IGNORECASE):
                        ai.restaurant = d.REST[d.DISH[exact_dish]["restaurant_id"]]["name"]
                # Rank only variants that match the explicit item; filters
                # inferred from words in a dish/venue must not erase it.
            elif ai.mode == "swap":
                replacement_source = (
                    "swap it for " + natural_edit.replacement
                    if natural_edit and natural_edit.mode == "swap" and natural_edit.replacement
                    else source
                )
                ai.query, allowed_dishes = ground_replacement(replacement_source, d.DISH)
                ai.spend = order_spend(source)
            elif ai.mode == "quantity":
                if editing is None and not self.quantity_followup:
                    return result("Please specify the item and a whole quantity to change.", "clarify")
                ai.spend = order_spend(source)
            avoid = normalize(ai.allergens)
        except (GroundingError, HistoryGroundingError) as exc:
            return result(str(exc), "clarify")
        except ValueError:
            return result(
                "Please clarify the quantity or allergen before I change your cart.",
                "clarify",
            )
        is_search = ai.mode == "search"
        if history.enabled and not history_request and (
            history.tried or history.preferences.get("cuisine") or history.preferences.get("spice") in ("mild", "spicy")
        ) and (is_search or (ai.mode == "order" and (allowed_dishes is None or len(allowed_dishes) > 1))):
            self.personalization_epoch = memory_epoch(history.preferences)
        # A browse limit may be revised until the customer explicitly
        # selects or orders. Explicit order-wide restrictions and safety
        # constraints remain monotonic, including across new browse topics.
        action_cap = ai.money.maximum if ai.money and ai.money.scope == "total" else ai.spend if not ai.money else None
        persistent = combine(
            self.mem.get("rules", {}),
            {
                # Browse-only diet/ETA/cap are revisable task slots, not
                # monotonic order rules. Explicit declarations already
                # persisted through record_food_restrictions.
                "diet": ai.diet if not is_search else None,
                "allergens": avoid,
                "max_total": action_cap if ai.mode not in ("search", "clarify") else None,
                "max_eta": ai.minutes if not is_search else None,
            },
        )
        self.mem["rules"] = persistent
        rules = combine(
            persistent, {
                "max_total": ai.spend,
                "max_eta": browse_task.minutes if browse_task is not None else ai.minutes,
                "diet": ai.diet,
            },
        ) if is_search else persistent
        if requested_allergens(self.text).intersection(
            set(rules.get("allergens", [])) | set(self.user.profile["allergens"])
        ):
            return result(
                "That request conflicts with an allergen to avoid. What would you like without it?",
                "clarify",
            )
        previous = self.mem.get("last_search", {})
        if ai.mode == "quantity" and previous:
            search = {**previous, "quantity": ai.quantity}
        else:
            search = {
                "query": ai.query,
                "cuisine": ai.cuisine,
                "restaurant": ai.restaurant,
                "quantity": ai.quantity,
                "min_spice": 4 if ai.spice == "spicy" else None,
                "max_spice": 2 if ai.spice == "mild" else None,
                "language": ai.language,
            }
        self.mem["last_search"] = search
        self.reply_search = ai.mode == "search" and not avoid and not category_browse and not history_request
        if ai.mode == "clarify" and (
            ai.clarify_message or not self.quantity_followup
        ):
            return result(
                ai.clarify_message or "What cuisine or dish are you in the mood for?",
                "clarify",
            )
        cart = await self.tool("view_cart", **self.scope)
        if not cart["ok"]:
            return result(cart["message"], "blocked")
        self.mem["host"] = cart["host"]
        if repeat_last and cart["items"]:
            return result("Your cart already has items. Review it before repeating a last order.", "clarify")
        lines = [it for it in cart["items"] if it["mine"]]
        history_eligible = None
        history_quantities = history_order.quantities if history_request and history_request.mode == "last" else {}
        if history_request:
            bound = min(cart["budget"], rules.get("max_total", cart["budget"]))
            remaining = max(0, bound - cart["total"])
            history_eligible = frozenset(
                did for did in history.candidates(history_request)
                if (not cart["restaurant"] or d.REST[d.DISH[did]["restaurant_id"]]["name"] == cart["restaurant"])
                and d.DISH[did]["price"] * history_quantities.get(did, ai.quantity) <= remaining
            )
            if allowed_dishes is not None:
                history_eligible &= allowed_dishes
            allowed_dishes = history_eligible


        def norm(value):
            return " ".join(re.findall(r"\w+", value.casefold()))

        def line_matches(target):
            name = norm(target)
            return [
                item for item in cart["items"]
                if name and line_matches_target(item, target)
            ]

        target = (
            editing.target if editing and ai.mode == "quantity"
            else natural_edit.target if natural_edit and natural_edit.mode == ai.mode
            else cart_edit_target(source, ai.mode)
        )
        decrement = editing is not None and editing.operation == Operation.DECREMENT
        double = editing is not None and editing.operation == Operation.MULTIPLY
        increment = editing is not None and editing.operation == Operation.INCREMENT
        if self.quantity_followup:
            pending = self.quantity_followup
            if (pending.cart, pending.revision) != (cart["cart_id"], cart["revision"]):
                self.retire_dishes([item.dish_id for item in pending.lines])
                return result("The cart changed. Review it again.", "clarify")
            ai.mode = "quantity"
            ai.quantity = pending.quantity
            double = pending.operation == Operation.MULTIPLY
            increment = pending.operation == Operation.INCREMENT
            target = ""
            self.mem["last_search"] = {**previous, "quantity": ai.quantity}
        if ai.mode == "clarify":
            return result(
                ai.clarify_message or "What cuisine or dish are you in the mood for?",
                "clarify",
            )
        if ai.mode in ("quantity", "swap", "remove"):
            if target is None:
                return result("Which item should I change, and how?", "clarify")
            if self.swap_answer:
                pending, line_id = self.swap_answer
                if (pending.cart, pending.revision) != (cart["cart_id"], cart["revision"]):
                    return result("The cart changed. Review it again.", "clarify")
                selected = [item for item in lines if item["line_id"] == line_id]
            elif self.quantity_followup:
                selected = [item for item in lines if item["line_id"] == self.quantity_line_id]
            elif target:
                selected = line_matches(target)
                if ai.mode == "swap":
                    selected = [item for item in selected if item["mine"]]
                    if not selected and (phrase := norm(target)) in {
                        "dosa", "idli", "biryani", "paneer", "paratha", "chicken", "salad"
                    }:
                        selected = [
                            item for item in lines
                            if f" {phrase} " in f" {norm(item['name'])} "
                        ]
                if len(selected) == 1 and not selected[0]["mine"]:
                    return result("Select your own cart item.", "blocked")
            else:
                selected = lines
            if len(selected) != 1:
                if len(selected) > 100:
                    self.mem["require_explicit_dish"] = True
                    return result("Please name the exact item and change together; I won't guess.", "clarify")
                if ai.mode == "swap" and 1 < len(selected) <= 100:
                    self.save_question(SwapQuestion(
                        **scope_fields(self.user, cart),
                        intent=ai, text=source, lines=line_options(selected),
                    ))
                    options = ", ".join(f"{it['name']} ({it['dish_id']})" for it in selected)
                    return result(f"Which item should I swap? {options}", "clarify")
                if (
                    not target
                    and ai.mode == "quantity"
                    and not decrement
                    and (editing is not None or quantity_request(self.text) is not None)
                    and 1 < len(lines) <= 100
                ):
                    self.save_question(QuantityQuestion(
                        **scope_fields(self.user, cart), quantity=ai.quantity,
                        operation=Operation.MULTIPLY if double else Operation.INCREMENT if increment else Operation.SET_TOTAL,
                        lines=line_options(lines),
                    ))
                return result("Which item should I change?", "clarify")
            line = selected[0]
            if ai.mode == "quantity" and (double or increment):
                ai.quantity = 2 * line["quantity"] if double else line["quantity"] + ai.quantity
                if ai.quantity > 100:
                    return result("Maximum quantity is 100.", "blocked")
                self.mem["last_search"]["quantity"] = ai.quantity
            if ai.mode == "quantity" and decrement:
                ai.quantity = line["quantity"] - editing.amount
                if ai.quantity < 0:
                    return result("That quantity exceeds the number in your cart. I haven't changed it.", "clarify")
                if ai.quantity == 0:
                    # Zero is unambiguous only after resolving one owned line.
                    return await self.edit({
                        **self.scope, "line_id": line["line_id"], "operation": "remove",
                        "expected_revision": cart["revision"],
                    })
                self.mem["last_search"]["quantity"] = ai.quantity
            if ai.mode != "swap":
                if ai.mode == "quantity" and ai.money:
                    if ai.money.scope == "remaining":
                        return result("Is that amount for additional items or the new line total?", "clarify")
                    lower, upper = ai.money.unit_bounds(ai.quantity)
                    price = d.DISH[line["dish_id"]]["price"]
                    if (lower is not None and price < lower) or (upper is not None and price > upper):
                        return result("That quantity does not fit the stated price range. Your cart is unchanged.", "blocked")
                return await self.edit(
                    {
                        **self.scope,
                        "line_id": line["line_id"],
                        "operation": "remove" if ai.mode == "remove" else "set",
                        "quantity": ai.quantity,
                        "expected_revision": cart["revision"],
                        "constraints": rules if cart["host"] else None,
                    }
                )
        if target_order and target_order.operation == Operation.ADD:
            matches = [item for item in lines if item["dish_id"] in target_order.dish_ids]
            if len(matches) > 1:
                return result("Which existing dish variant should I add? Use its exact name or code.", "clarify")
        if target_order and target_order.operation in (Operation.INCREMENT, Operation.SET_TOTAL):
            selected = [item for item in lines if item["dish_id"] in target_order.dish_ids]
            if len(selected) > 1 or (target_order.operation == Operation.INCREMENT and not selected):
                return result("Which existing item should I change? Use its exact name or code.", "clarify")
            if selected:
                line = selected[0]
                final = QuantityOperation(target_order.operation, "", target_order.quantity).final_quantity(line["quantity"])
                if not 1 <= final <= 100:
                    return result("Maximum quantity is 100.", "blocked")
                if ai.money:
                    if ai.money.scope == "remaining":
                        return result("Is that amount for additional items or the new line total?", "clarify")
                    lower, upper = ai.money.unit_bounds(final)
                    price = d.DISH[selected[0]["dish_id"]]["price"]
                    if (lower is not None and price < lower) or (upper is not None and price > upper):
                        return result("That quantity does not fit the stated price range. Your cart is unchanged.", "blocked")
                self.mem["last_search"]["quantity"] = final
                return await self.edit({
                    **self.scope,
                    "operation": "set",
                    "line_id": line["line_id"],
                    "quantity": final,
                    "expected_revision": cart["revision"],
                    "constraints": rules if cart["host"] else None,
                })
            # A supported ADD followed by SET_TOTAL contains one final
            # quantity; when the item isn't present one ADD is the full edit.
        filters = {
            "query": ai.query,
            "cuisine": ai.cuisine or None,
            "query_scope": "dish",
            "diet": rules.get("diet"),
            "allergens": rules.get("allergens"),
            "max_eta": rules.get("max_eta"),
            "max_price": rules.get("max_total"),
            "min_spice": 4 if ai.spice == "spicy" else None,
            "max_spice": 2 if ai.spice == "mild" else None,
            "cart_id": cart["cart_id"],
            "expected_revision": cart["revision"],
            "quantity": ai.quantity,
        }
        if is_search and cart["items"] and re.search(
            r"\b(?:replacement|replace (?:my|the|this|a|an) (?:cart )?item|"
            r"swap (?:my|the|this|a|an) (?:cart )?item)\b", source.casefold(),
        ):
            return result("Which exact cart item should I replace? I won't add another dish as a replacement.", "clarify")
        if ai.mode == "swap":
            ai.quantity = line["quantity"]
            if natural_edit and natural_edit.replacement and allowed_dishes:
                venue = d.DISH[line["dish_id"]]["restaurant_id"]
                matches = [
                    did for did in allowed_dishes
                    if d.DISH[did]["restaurant_id"] == venue
                ]
                if len(matches) > 1:
                    return result(
                        "There are several matching replacements here. Choose its exact menu code; "
                        "I haven't changed your cart.", "clarify",
                    )
            if ai.money and ai.money.scope == "remaining":
                return result("Do you want to replace this line or add another dish using your remaining budget?", "clarify")
        money = browse_task.money if browse_task else ai.money
        add_on = ai.mode != "swap" and (
            bool(money and money.scope == "remaining") or additional_browse(source)
            or bool(browse_task and browse_task.add_on)
        )
        if add_on and cart["restaurant"]:
            if ai.restaurant and ai.restaurant.casefold() != cart["restaurant"].casefold():
                return result("Your cart is from another restaurant. Choose a dish there or ask to replace the basket.", "clarify")
            ai.restaurant = cart["restaurant"]
            search["restaurant"] = ai.restaurant
            if browse_task:
                restaurant_id = next((rid for rid, r in d.REST.items() if r["name"] == ai.restaurant), None)
                browse_task = browse_task.model_copy(update={"restaurant": ai.restaurant, "restaurant_id": restaurant_id, "add_on": True})
                self.mem["browse_context"] = browse_task.model_dump()
        try:
            min_price, maximum = candidate_unit_bounds(
                money, ai.quantity, cap=persistent.get("max_total"),
                basket_total=cart["total"], basket_budget=cart["budget"], add_on=add_on,
            )
        except ValueError:
            return result("Please specify the browse quantity and price range.", "clarify")
        if (maximum is not None and maximum < 0) or (min_price is not None and maximum is not None and min_price > maximum):
            return result("No option can satisfy those bounds and quantity. Which filter should change?", "no_match")
        filters["min_price"] = min_price
        filters["max_price"] = maximum
        if browse_task:
            filters["dish_type"] = browse_task.dish_type
            filters["min_dish_rating"] = browse_task.min_dish_rating
            filters["min_spice"] = browse_task.min_spice
            filters["max_spice"] = browse_task.max_spice
        restaurants = []
        target_id = None
        if ai.mode == "swap":
            old = d.DISH[line["dish_id"]]
            ai.quantity = line["quantity"]
            filters.update(quantity=ai.quantity, shared=line["shared"])
            if "less spicy" in source.casefold():
                if old["spice_level"] <= 0:
                    return result("No milder swap available. Your item is unchanged.", "no_match")
                filters["query"] = ""
                filters["max_spice"] = old["spice_level"] - 1
            restaurants = [{"id": old["restaurant_id"]}]
        else:
            if ai.restaurant:
                target = next(
                    (
                        r
                        for r in d.REST.values()
                        if r["name"].casefold() == ai.restaurant.casefold()
                    ),
                    None,
                )
                if not target:
                    return result(
                        f"I couldn’t find a restaurant named {ai.restaurant}. Could you check the name or tell me a dish?",
                        "clarify",
                    )
                target_id = target["id"]
                restaurants = [{"id": target_id}]
            else:
                offset = 0
                while True:
                    full_comparison = bool(browse_task and browse_task.exclude_cheapest)
                    found = await self.tool("search_restaurants", **filters,
                                            min_rating=browse_task.min_restaurant_rating if browse_task else None,
                                            **({"limit": 30, "offset": offset} if history_request or full_comparison else {}))
                    if not found["ok"]:
                        return result(found["message"], "blocked")
                    restaurants.extend(found["restaurants"])
                    next_offset = found.get("next_offset")
                    if full_comparison and not history_request and (
                        next_offset is not None or found.get("count") != len(restaurants)
                    ):
                        return result("Narrow the restaurant or price range so I can compare all eligible prices.", "clarify")
                    if full_comparison and history_request and next_offset is not None and next_offset <= offset:
                        return result("I couldn’t compare all eligible prices. Narrow the restaurant or price range.", "clarify")
                    if not history_request or next_offset is None or next_offset <= offset:
                        if full_comparison and found.get("count") != len(restaurants):
                            return result("I couldn’t compare all eligible prices. Narrow the restaurant or price range.", "clarify")
                        break
                    offset = next_offset
        if browse_task and browse_task.excluded_restaurant:
            restaurants = [r for r in restaurants if r["id"] != browse_task.excluded_restaurant]
        fav = history.tried if history.enabled else frozenset()
        if history_request and not target_id:
            restaurants = [r for r in restaurants if history_eligible.intersection(r.get("matching_dish_ids", []))]
        comparison_floor = None
        if browse_task and browse_task.exclude_cheapest and not target_id:
            allowed = allowed_dishes
            if history_request:
                allowed = history_eligible if allowed is None else allowed.intersection(history_eligible)
            comparison_floor, restaurants = cheapest_matches(
                restaurants, d.DISH, allowed=allowed, excluded=browse_task.excluded_dish,
            )
        hour = datetime.now(timezone(timedelta(hours=5.5))).hour
        sky = None
        sky_loaded = bool(history_request and history_request.mode != "untried")
        choices = []
        if history_request and history_request.mode != "untried" and not target_id:
            restaurants.sort(key=lambda r: min(
                (history.rank_key(did) for did in history_eligible.intersection(r.get("matching_dish_ids", []))),
                default=(0, 0, r["id"]),
            ))
        else:
            restaurants.sort(key=lambda r: (
                not bool(fav.intersection(r.get("matching_dish_ids", []))),
                bool(history.enabled and history.preferences.get("cuisine") and r.get("cuisine") != history.preferences["cuisine"]),
                r.get("price", 0) > cart["budget"],
            ))
        venue_limit = len(restaurants) if history_request and history_request.mode == "last" else (
            3 if history_request and history_request.mode != "untried" else 2 if ai.mode == "order" else 4
        )
        for r in restaurants[:venue_limit]:
            menu = await self.tool(
                "get_menu",
                restaurant_id=r["id"],
                **filters,
            )
            if not menu["ok"]:
                if history_request and menu.get("code") in ("CITY", "CLOSED"):
                    continue
                return result(menu["message"], "blocked")
            if not menu["restaurant"]["is_open"]:
                if target_id:
                    return result(
                        f"{menu['restaurant']['name']} is closed right now. Should I look for another option?",
                        "blocked",
                    )
                continue
            if browse_task and browse_task.min_restaurant_rating is not None and menu["restaurant"]["rating"] < browse_task.min_restaurant_rating:
                continue
            if not sky_loaded:
                sky = await weather(menu["restaurant"]["city"])
                sky_loaded = True
            for dish in menu["dishes"]:
                if allowed_dishes is not None and dish["id"] not in allowed_dishes:
                    continue
                if ai.mode == "swap":
                    if dish["id"] == line["dish_id"]:
                        continue
                    # A swap must fit alongside the other lines in the basket.
                    proposed = cart["total"] - line["subtotal"] + dish["price"] * line["quantity"]
                    if proposed > cart["budget"]:
                        continue
                if (
                    rules.get("max_total") is not None
                    and dish["price"] * ai.quantity > rules["max_total"]
                ):
                    continue
                if min_price is not None and dish["price"] < min_price:
                    continue
                if filters.get("max_price") is not None and dish["price"] > filters["max_price"]:
                    continue
                if browse_task and browse_task.dish_type is not None and dish["veg_type"] != browse_task.dish_type:
                    continue
                if browse_task and browse_task.min_dish_rating is not None and dish["rating"] < browse_task.min_dish_rating:
                    continue
                if comparison_floor is not None and dish["price"] <= comparison_floor:
                    continue
                if browse_task and browse_task.excluded_dish and (browse_task.excluded_dish.casefold() == dish["id"].casefold() or all(
                    token in surface(dish["name"]) for token in surface(browse_task.excluded_dish).split()
                )):
                    continue
                entry = {
                    **dish,
                    "restaurant": menu["restaurant"]["name"],
                    "cuisine": menu["restaurant"]["cuisine"],
                    "restaurant_rating": menu["restaurant"]["rating"],
                }
                score, why = rank(entry, history.preferences, fav, hour, sky)
                within = dish["price"] * ai.quantity <= cart["budget"]
                choices.append(
                    {**entry, "score": score + (20 if within else 0), "why": why}
                )
        if browse_task and browse_task.exclude_cheapest:
            if target_id:
                comparison_floor, choices = remove_cheapest(choices)
            browse_task = browse_task.model_copy(update={"excluded_cheapest_price": comparison_floor})
        if self.personalization_epoch is not None and not self.personalization_current(self.personalization_epoch):
            self.personalization_epoch = None
            self.clear_history_context()
            return result("Preference memory changed. Ask for fresh options without old history.", "clarify")
        if history_request and history_request.mode != "untried":
            choices.sort(key=lambda x: history.rank_key(x["id"]))
        else:
            choices.sort(key=lambda x: (-x["score"], x["eta_minutes"], x["id"]))
        if history_request and history_request.mode == "last":
            expected = set(history_quantities)
            found_ids = {item["id"] for item in choices}
            if expected != found_ids or sum(item["price"] * history_quantities[item["id"]] for item in choices) > remaining:
                choices = []
            elif len(expected) > 3:
                return result("Your last personal order contains more than three different dishes. Tell me which exact item to repeat.", "clarify")
        if not choices and ai.mode == "swap":
            return result("No matching replacement here. Your item is unchanged.", "no_match")
        if not choices:
            self.mem.pop("options", None)
            self.mem.pop("options_revision", None)
            task = (browse_task or BrowseFrame.from_intent(ai)).with_results([]) if is_search else None
            if task:
                self.mem["browse_context"] = task.model_dump()
                # This is the ordinary discover/search branch, not a resumed
                # old offer. Preserve that proof even after a previous miss.
                if (shadow := getattr(self.admission, "shadow", None)) is not None:
                    shadow["read_offer"] = {
                        "read_purpose": "browse",
                        "read_quantity": task.quantity,
                    }
                if history_request:
                    self.mem["browse_personalization_epoch"] = self.personalization_epoch
            if history_request:
                if task:
                    self.save_question(ReadOffer(
                        **scope_fields(self.user, cart), purpose="browse", quantity=task.quantity,
                        browse_spend=task.spend, allow_other_dish=False, query=task.query,
                        cuisine=task.cuisine, restaurant=task.restaurant,
                        min_spice=task.min_spice, max_spice=task.max_spice, browse_task=task,
                    ))
                return result("No eligible dishes from that history fit the current restaurant, budget and dietary filters. Tell me a different filter or explicitly ask for general options.", "no_match")
            if add_on:
                remaining = max(0, cart["budget"] - cart["total"])
                return result(f"No additional item fits within the remaining ₹{remaining}. Your cart and limit are unchanged.", "no_match")
            if (
                ai.mode == "order" and target_order and target_order.operation == Operation.SET_TOTAL
                and allowed_dishes and not self.cart_id and not cart["items"]
                and cart.get("order_limit") is not None and ai.quantity > 1
            ):
                listed = [d.DISH[did]["price"] for did in allowed_dishes
                          if d.REST[d.DISH[did]["restaurant_id"]]["city"].casefold() == self.user.profile["city"].casefold()]
                if listed and min(listed) * ai.quantity > cart["order_limit"]:
                    lowest = min(listed)
                    return result(
                        f"{ai.quantity} of that dish would cost at least ₹{lowest * ai.quantity} "
                        f"(lowest listed matching price ₹{lowest} each in your city), above your "
                        f"₹{cart['order_limit']} order limit. Your cart is unchanged.",
                        "no_match",
                    )
            self.save_question(ReadOffer(
                **scope_fields(self.user, cart), purpose="browse", quantity=ai.quantity,
                browse_spend=ai.spend if is_search else rules.get("max_total"),
                allow_other_dish=not bool(
                    (followup and frame) or (task and task.topic_status == "unavailable")
                    or (browse_task and (
                        browse_task.min_dish_rating is not None or browse_task.min_restaurant_rating is not None
                        or browse_task.exclude_cheapest
                    ))
                ), query=ai.query,
                cuisine=ai.cuisine, restaurant=ai.restaurant,
                min_spice=filters.get("min_spice"), max_spice=filters.get("max_spice"),
                browse_task=task,
            ))
            if task and task.topic_status == "unavailable":
                return result("I couldn't find that kind of food or drink in the catalogue. Which topic or filter would you like to change?", "no_match")
            if browse_task and (browse_task.min_dish_rating is not None or browse_task.min_restaurant_rating is not None or browse_task.exclude_cheapest):
                if browse_task.min_dish_rating is not None and browse_task.min_restaurant_rating is not None:
                    preference = "your minimum dish and restaurant ratings"
                elif browse_task.min_restaurant_rating is not None:
                    preference = "your minimum restaurant rating"
                elif browse_task.min_dish_rating is not None:
                    preference = "your minimum dish rating"
                else:
                    preference = "excluding the lowest-priced choices"
                return result(
                    f"No menu item matches all your filters, including {preference}. "
                    "Would you like to change a filter? Your cart is unchanged.",
                    "no_match",
                )
            return result(
                "I couldn’t find a matching option in your city under these restrictions. "
                + ("Would you like to change a filter?" if followup and frame else "Would you like another dish?"),
                "no_match",
            )
        selected = []
        seen = set()
        max_selected = 1 if history_request and history_request.mode == "favorite" else 3
        for x in choices:
            identity = x["id"] if history_request and history_request.mode != "untried" else x["name"]
            if identity not in seen:
                seen.add(identity)
                selected.append(x)
            if len(selected) == max_selected:
                break
        latest = await self.tool("view_cart", **self.scope)
        if not latest["ok"] or latest["closed"] or latest["revision"] != cart["revision"]:
            return result(latest.get("message") or "The cart changed. Review it again.", "blocked")
        if is_search:
            # Only rows actually presented to the user can authorize an
            # ordinal/deictic selection. An order preview hides other ranked
            # candidates and must not make those selectable on a later turn.
            self.mem.update(
                options=[x["id"] for x in selected],
                quantity=ai.quantity,
                options_revision=cart["revision"],
                options_spend=ai.spend,
            )
            task = browse_task or BrowseFrame.from_intent(ai)
            if history_request:
                task = task.model_copy(update={"history_mode": history_request.mode,
                    "restaurant_id": history_request.restaurant_id, "excluded_restaurant": history_request.excluded_restaurant,
                    "excluded_dish": history_request.excluded_dish, "exclude_last": history_request.exclude_last})
            self.mem["browse_context"] = task.with_results(selected).model_dump()
            # Bind this actual fresh search to the current shadow outcome.
            if (shadow := getattr(self.admission, "shadow", None)) is not None:
                shadow["read_offer"] = {
                    "read_purpose": "browse",
                    "read_quantity": task.quantity,
                }
            if self.personalization_epoch is not None:
                self.mem["browse_personalization_epoch"] = self.personalization_epoch
        pick = selected[0]
        if history_request and history_request.mode in ("usual", "favorite") and ai.mode == "order":
            first_rank = history.rank_key(pick["id"])[:2]
            if sum(history.rank_key(item["id"])[:2] == first_rank for item in choices) > 1:
                return result("Your previous favourites are tied. Which exact dish should I add?", "clarify")
        if ai.mode in ("order", "swap"):
            args = {
                **self.scope,
                "dish_id": pick["id"],
                "quantity": ai.quantity,
                "expected_revision": cart["revision"],
                "constraints": rules if cart["host"] else None,
            }
            if ai.mode == "swap":
                args.update(
                    operation="swap", line_id=line["line_id"], quantity=line["quantity"]
                )
            return await self.edit(args)
        msg = (
            "Yeh options kaise hain?"
            if ai.language == "hi"
            else "Here’s what I found. Which would you like?"
        )
        if browse_task and browse_task.exclude_cheapest and comparison_floor is not None:
            msg = f"I excluded the lowest eligible listed price of ₹{comparison_floor} per item. Which of these would you like?"
        elif browse_task and (browse_task.min_dish_rating is not None or browse_task.min_restaurant_rating is not None):
            subject = "dish and restaurant" if browse_task.min_dish_rating is not None and browse_task.min_restaurant_rating is not None else (
                "restaurant" if browse_task.min_restaurant_rating is not None else "dish"
            )
            msg = f"These meet your {subject} rating filter and other search constraints. Which would you like?"
        if history_request:
            if history_request.mode == "last":
                names = ", ".join(f"{history_quantities[x['id']]} × {x['name']}" for x in selected)
                msg = f"Your last delivered personal order had {names}. These are current menu items; choose one or tell me the quantity."
            elif history_request.mode == "untried":
                msg = f"These aren't in your personal history from {HISTORY_WINDOW}. Which would you like?"
            elif history_request.mode == "favorite":
                msg = "This is your most frequently ordered eligible personal dish in recent delivered history. Would you like it?"
            else:
                msg = "Here are your eligible previous favourites from recent delivered orders, ranked by how often you ordered them. Which would you like?"
        return result(msg, "options", options=selected, weather=sky)

    async def run(self):
        previous_epoch = self.mem.get("reply_personalization_epoch")
        previous_reply = self.mem.pop("reply_context", None)
        if previous_epoch is not None and not self.personalization_current(previous_epoch):
            previous_reply = None
        graph = StateGraph(Flow)
        graph.add_node("route", self.route)
        graph.add_edge(START, "route")
        for name in ("approval", "choice", "review", "discover"):
            graph.add_node(name, getattr(self, name))
            graph.add_edge(name, END)
        graph.add_conditional_edges("route", lambda v: v.get("phase", END))
        final = await graph.compile().ainvoke({"result": {}})
        answer = final["result"]
        if (
            final.get("phase") != "discover"
            and answer["kind"] not in ("options", "no_match")
            and not getattr(self, "social_turn", False)
            and self.s not in CART_READ
            and natural_cart_request(self.text) != "read"
        ):
            # A cart action, decline, unrelated command or completed order
            # ends the browse context. Existing exact option and approval
            # routing remains independently guarded.
            self.mem.pop("browse_context", None)
            self.mem.pop("browse_personalization_epoch", None)
        declaration = food_declaration(self.text)
        if (
            replies.enabled()
            and self.live
            and not self.evaluation
            and final.get("phase") == "discover"
            and self.reply_search
            and not self.quantity_followup
            and not self.mem.get("unverified_restrictions")
            and not (declaration.allergens or declaration.unknown or declaration.diet or declaration.clarify)
        ):
            language = replies.reply_language(
                self.text, self.mem.get("last_search", {}).get("language"),
            )
            context = replies.discovery_context(answer, self.trace, language)
            if context is not None:
                with d.transaction(False) as db:
                    preferences = db.scalar(select(d.User.preferences).where(d.User.id == self.user.id)) or {}
                remember = preferences.get("enabled", True) is True
                if previous_epoch is not None and not memory_epoch_matches(preferences, previous_epoch):
                    previous_reply = None
                if self.personalization_epoch is not None and not memory_epoch_matches(preferences, self.personalization_epoch):
                    self.personalization_epoch = None
                    self.retire_options()
                    self.clear_history_context()
                    return {**result("Preference memory changed. Ask for fresh options without old history.", "clarify")["result"],
                            "trace": self.trace, "usage": self.usage}
                next_context = await replies.contextualize(
                    answer, self.usage, context,
                    previous_reply if remember else None, self.user.id,
                )
                if remember:
                    self.mem["reply_context"] = next_context
        if answer["kind"] == "options" and answer.get("options"):
            # The result set is an immutable server-side selection reference,
            # not a checkout authorization or an LLM-generated capability.
            frame = BrowseFrame.load(self.mem.get("browse_context"))
            shown = {
                "id": d.uid(),
                "options": [dish["id"] for dish in answer["options"]],
                "generation": self.admission.generation,
                "origin_revision": self.admission.revision,
                "cart_revision": self.mem["options_revision"],
                "quantity": self.mem.get("quantity", 1),
                "spend": self.mem.get("options_spend"),
                "frame": frame.model_dump() if frame else {},
                "expires": d.now() + 300,
            }
            if self.personalization_epoch is not None:
                shown["personalization_epoch"] = self.personalization_epoch
            self.mem["result_set"] = shown
            answer["result_set"] = {k: shown[k] for k in ("id", "expires", "cart_revision")}
        else:
            self.retire_options()
        if self.personalization_epoch is not None and answer["kind"] != "order":
            self.mem["reply_personalization_epoch"] = self.personalization_epoch
        else:
            self.mem.pop("reply_personalization_epoch", None)
        return {**answer, "trace": self.trace, "usage": self.usage}


async def conversation(
    raw,
    user,
    text,
    request_id,
    cart_id=None,
    app=None,
    base="http://127.0.0.1:8000",
    notify=None,
    live=False,
    evaluation=False,
    admission=None,
    view_id=None,
    selection=None,
):
    if admission is None:
        admission = replay.reserve(raw, user, text, request_id, cart_id, view_id, selection)
    if isinstance(admission, d.Problem):
        raise admission
    if isinstance(admission, dict):
        return admission
    # Alias the personal cart exactly as the original agent expects, but the
    # ledger, generation and server-side fence use its canonical identifier.
    cart_id = None if admission.cart == user.id else admission.cart
    memory = admission.memory
    try:
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app) if app else None,
                headers={
                    "Authorization": "Bearer " + raw,
                    replay.HEADER: admission.lease,
                },
                timeout=25,
            ) as http,
            streamable_http_client(base + "/mcp", http_client=http) as (
                rx,
                tx,
                _,
            ),
            ClientSession(rx, tx) as client,
        ):
            await client.initialize()
            turn = Turn(
                client,
                user,
                text,
                memory,
                cart_id,
                request_id,
                notify,
                live,
                evaluation,
                raw=raw,
                admission=admission,
            )
            reply = await turn.run()
    except BaseException as exc:
        # CancelledError intentionally included. A hard process death is
        # recovered from the durable reservation/receipts at lease expiry.
        settled = replay.complete(admission, memory, None, raw)
        if not settled and isinstance(exc, Exception):
            # The SDK may wrap a domain error in an ExceptionGroup. The
            # durable fence, rather than the wrapper's shape, determines
            # whether this is a superseded request or ordinary recovery.
            raise d.Problem("CHAT_STALE", "This chat request is no longer active. Review current state.") from exc
        raise
    if not replay.complete(admission, memory, reply, raw):
        raise d.Problem("CHAT_STALE", "This chat request is no longer active. Review current state.")
    # Only the already committed authoritative outcome may be observed. No
    # observer awaits work, creates receipts, or runs again on a cached replay.
    shadow = getattr(admission, "shadow", None)
    if shadow is not None and shadow.get("outcome") is not None:
        try:
            from . import turn_integration
            turn_integration.record_legacy_outcome(admission.request, shadow["outcome"])
            await turn_integration.observe_shadow_nonblocking(
                shadow["snapshot"], text, facts=shadow["facts"],
                turn_key=admission.request,
                financial_pending=shadow["financial_pending"],
            )
        except asyncio.CancelledError:
            # Preserve genuine client/task cancellation; never convert an
            # observer-only exception into primary recovery after commit.
            if asyncio.current_task() is not None and asyncio.current_task().cancelling():
                raise
        except Exception:  # noqa: BLE001 - postcommit observation only
            log.debug("Shadow observer skipped after an error.")
        finally:
            # A rejected admission/saturation cannot retain a join entry.
            try:
                turn_integration.pop_legacy_outcome(admission.request)
            except Exception:  # noqa: BLE001 - postcommit observation only
                log.debug("Shadow observer cleanup skipped.")
    return reply


async def emit_text(reply, queue):
    for word in reply["text"].split(" "):
        await queue.put({"delta": word + " "})
        await asyncio.sleep(0.018)


async def stream(app, raw, user, text, request_id, cart_id, admission=None, view_id=None, selection=None):
    queue = asyncio.Queue()

    async def produce():
        try:
            reply = await conversation(
                raw,
                user,
                text,
                request_id,
                cart_id,
                app=app,
                notify=queue.put,
                admission=admission, view_id=view_id, selection=selection,
                live=bool(os.getenv("GENIE_MODEL") or os.getenv("DEEPSEEK_API_KEY")),
            )
            replay.delivery(raw, user, request_id, cart_id, view_id)
            await emit_text(reply, queue)
            await queue.put({"done": reply})
        except Exception as e:
            log.exception("Chat request failed")
            await queue.put(
                {
                    "error": str(e)
                    if isinstance(e, d.Problem)
                    else "I couldn’t finish. Check your cart before retrying.",
                    "code": e.body["code"] if isinstance(e, d.Problem) else "CHAT_RECOVERY_REQUIRED",
                }
            )
        finally:
            await queue.put(None)

    task = asyncio.create_task(produce())
    try:
        while (entry := await queue.get()) is not None:
            if "done" in entry:
                # Graph completion can precede animated text by several
                # seconds. Do not send old cards after a newer reset/turn.
                try:
                    entry.update(replay.delivery(raw, user, request_id, cart_id, view_id))
                except d.Problem as problem:
                    entry = {"error": str(problem), "code": problem.body["code"]}
            yield json.dumps(entry) + "\n"
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            if isinstance(admission, replay.Admission):
                # If the stream was cancelled before produce entered
                # conversation(), clear only that exact reservation.
                replay.complete(admission, admission.memory, None, raw)
