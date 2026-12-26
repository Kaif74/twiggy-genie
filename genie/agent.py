"""A graph run handles one customer turn. PostgreSQL checkpoints the next allowed action."""

import asyncio
import json
import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone
from typing import TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from sqlalchemy import select

from . import db as d
from . import replies
from .browse import (
    BrowseFrame,
    ambiguous_cart_reference,
    has_explicit_topic,
    refine,
    refinement_kind,
    requires_context,
)
from .cart_actions import (
    GroundingError,
    Operation,
    QuantityOperation,
    category_only_order,
    choice_reference,
    ground_order,
    ground_replacement,
    line_matches_target,
    negative_action,
    order_spend,
    quantity_like,
    quantity_operation,
    restaurant_only_order,
)
from .catalog import combine, normalize
from .commerce import clear_unverified_food_restriction, declare_chat_allergens, status
from .intent import (
    Intent,
    cart_edit_target,
    declared_food_restrictions,
    model_intent,
    order_constraints,
    parse,
    quantity_request,
    requested_action,
    requested_allergens,
)
from .pending import (
    BudgetQuestion,
    CartEdit,
    CheckoutFirst,
    CheckoutSecond,
    QuantityQuestion,
    ReadOffer,
    SwapQuestion,
    budget_capability_current,
    checkout_capability_current,
    line_options,
    load_pending,
    matching_line,
    revoke_chat_capability,
    scope_fields,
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
}
BUDGET_YES = {"yes", "yes please", "haan", "ha", "हाँ", "हां", "raise the limit"}
READ_ACCEPT = BUDGET_YES - {"raise the limit"} | READ_YES
DECLINE = NO | {"no, don't do it", "no don't do it", "don't do it", "not now", "mat karo", "no, cancel it", "no cancel it"}
CART_READ = {"cart", "view cart", "show cart", "show my cart"}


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
    ):
        self.client, self.user, self.text, self.mem = client, user, text, memory
        self.s = text.casefold().replace("’", "'").strip(" \n.!?,")
        self.cart_id, self.request_id = cart_id, request_id
        self.notify = notify
        self.trace = []
        self.usage = {}
        self.live = live
        self.evaluation = evaluation
        self.reply_search = False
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
        if self.notify:
            await self.notify({"tool": row})
        return data

    def restriction_clarification(self):
        names = self.mem.get("unverified_restrictions", [])
        if names:
            return result(
                "I can’t safely check " + ", ".join(names)
                + ". The catalogue only has peanut, tree nut, dairy, gluten, egg, shellfish and soy filters. "
                "I won’t add food or review an order while this is unresolved. "
                "If the restriction was entered in error, say 'clear unverified restriction'; "
                "otherwise verify ingredients separately.",
                "clarify",
            )

    async def record_food_restrictions(self):
        known, unknown = declared_food_restrictions(self.text)
        if not known and not unknown:
            return None
        prior_unknown = set(self.mem.get("unverified_restrictions", []))
        # Write member declarations before discovery even if no compatible meal
        # is found. Existing approvals must not outlive a new restriction.
        try:
            with d.transaction() as db:
                declare_chat_allergens(
                    db, self.user, self.cart_id, known,
                    unresolved=bool(unknown),
                )
        except d.Problem as problem:
            return result(str(problem), "blocked")
        self.mem["rules"] = combine(self.mem.get("rules", {}), {"allergens": known})
        if unknown:
            self.mem["unverified_restrictions"] = sorted(prior_unknown | set(unknown))
        return None

    def save_question(self, question):
        self.question = question
        self.mem["pending"] = question.model_dump(mode="json")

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
        self.retire_dishes(self.mem.pop("options", []))
        self.mem.pop("options_revision", None)
        self.mem.pop("options_spend", None)

    def revoke_question(self, raw):
        if not raw:
            return
        try:
            # Exact token only. Replay/fencing integration wraps this direct
            # write in the same authenticated, server-verified scope.
            with d.transaction() as db:
                revoke_chat_capability(db, self.user, self.cart_id, raw)
        except d.Problem:
            pass  # the actor no longer has an authorized cart

    def discard_question(self, *, retire=True, revoke=True):
        raw = self.mem.pop("pending", None)
        if retire and isinstance(self.question, (QuantityQuestion, SwapQuestion)):
            self.retire_dishes([line.dish_id for line in self.question.lines])
        if revoke:
            self.revoke_question(raw)
        self.question = None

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
        self.swap_answer = None
        self.quantity_followup = None
        self.quantity_line_id = None
        self.init_pending()
        if s in DECLINE:
            self.discard_question()
            self.retire_options()
            return result("Okay. I haven’t placed an order. Your cart is still here.", "declined")
        # A read-only offer can accept conversational affirmatives that are
        # never valid budget/checkout authorizations.
        if s in YES or s in READ_YES or s in BUDGET_YES:
            return {"phase": "approval"}
        if s in CART_READ:
            if isinstance(self.question, (CheckoutFirst, CheckoutSecond, BudgetQuestion)):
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
            return result(f"Your cart totals ₹{cart['total']}.", "cart", cart=cart)
        # Explicitly new actions abandon questions. Ambiguous answers to a
        # line-selection question remain questions, never bare-ID additions.
        line_question = self.question if isinstance(self.question, (QuantityQuestion, SwapQuestion)) else None
        if not line_question and self.question:
            self.discard_question()
        if s == "clear unverified restriction":
            self.discard_question()
            self.retire_options()
            # This explicit correction is distinct from reset, and cannot
            # clear known/allergens from cart rules or saved preferences.
            try:
                with d.transaction() as db:
                    clear_unverified_food_restriction(db, self.user, self.cart_id)
            except d.Problem as problem:
                return result(str(problem), "blocked")
            self.mem.pop("unverified_restrictions", None)
            return result(
                "I cleared the unverified restriction from this chat. Known and saved allergens still apply.",
                "clarify",
            )
        problem = await self.record_food_restrictions()
        if problem:
            self.discard_question()
            self.retire_options()
            return problem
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
            if not new_action or (choice_reference(s) and not re.fullmatch(r"(?:add|order|shared) d\d{4}", s)):
                if not await self.current_question_cart(line_question):
                    return result("The cart changed. Review it again.", "clarify")
                return result("Which cart item should I change? Use its exact name or code.", "clarify")
            self.discard_question()
        if not choice_reference(s):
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
        if re.match(r"^(track|where is|cancel)( my| the)?( last)? order", s):
            oid = self.mem.get("order")
            if not oid:
                with d.transaction(False) as db:
                    oid = db.scalar(
                        select(d.Order.id)
                        .where(d.Order.owner == self.user.id)
                        .order_by(d.Order.created.desc())
                    )
            if not oid:
                return result("There’s no recent order to check.", "clarify")
            receipt = await self.tool(
                "cancel_order" if s.startswith("cancel") else "track_order",
                order_id=oid,
            )
            if not receipt["ok"]:
                return result(receipt["message"], "blocked")
            return result(
                "Order " + receipt["status"].lower().replace("_", " ") + ".",
                "order",
                order=receipt,
            )
        if s.startswith(("remember ", "forget ", "disable memory")):
            with d.transaction() as db:
                u = db.get(d.User, self.user.id)
                prefs = {**u.preferences}
                if s.startswith(("forget", "disable")):
                    prefs = {"enabled": False}
                else:
                    prefs["enabled"] = True
                    if "mild" in s:
                        prefs["spice"] = "mild"
                    elif "spicy" in s:
                        prefs["spice"] = "spicy"
                    else:
                        match = next(
                            (
                                r["cuisine"]
                                for r in d.REST.values()
                                if r["cuisine"].lower() in s
                            ),
                            None,
                        )
                        if not match:
                            return result(
                                "Which cuisine or spice level should I remember?",
                                "clarify",
                            )
                        prefs["cuisine"] = match
                u.preferences = prefs
            return result(
                "Preferences updated. You can change these in your profile.", "memory"
            )
        if m := re.fullmatch(
            r"(?:set|raise|change)(?: my| the)? (?P<group>group )?"
            r"(?:limit|budget)(?: to)? ₹?(?P<limit>\d{1,6})",
            s,
        ):
            if m["group"]:
                if not self.cart_id:
                    return result(
                        "Open a group cart before changing its limit.", "clarify"
                    )
                cart = await self.tool("view_cart", **self.scope)
                if not cart["ok"]:
                    return result(cart["message"], "blocked")
                if not cart["group"]:
                    return result(
                        "Open a group cart before changing its limit.", "clarify"
                    )
            limit = int(m["limit"])
            res = await self.tool(
                "add_to_cart", operation="limit", new_limit=limit, **self.scope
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
        if choice := choice_reference(s):
            if (
                choice.dish_id and re.fullmatch(r"d\d{4}(?: please)?", s)
                and choice.dish_id not in self.mem.get("options", [])
                and (self.mem.get("require_explicit_dish")
                     or choice.dish_id in self.mem.get("retired_dish_ids", []))
            ):
                return result("That earlier choice is no longer active. Say add plus the exact dish code to add it.", "clarify")
            if choice.dish_id and re.match(r"^(?:add|order|shared)\s+d\d{4}", s):
                self.mem.pop("require_explicit_dish", None)
            return {"phase": "choice"}
        return {"phase": "discover"}

    async def approval(self, state):
        question = self.question
        if clarification := self.restriction_clarification():
            self.discard_question()
            self.retire_options()
            return clarification
        if not question:
            self.retire_options()
            return result("What would you like me to confirm? Let’s review the cart first.", "clarify")
        if isinstance(question, (QuantityQuestion, SwapQuestion)):
            return result("Which cart item should I change? Use its exact name or code.", "clarify")
        if isinstance(question, ReadOffer):
            if self.s not in READ_ACCEPT:
                self.discard_question()
                return result("That was only a search offer. Tell me what to look for.", "clarify")
            if not await self.current_question_cart(question):
                return result("The cart changed. Review it again.", "clarify")
            self.discard_question(retire=False, revoke=False)
            return await self.continue_search(question)
        allowed = BUDGET_YES if isinstance(question, BudgetQuestion) else YES
        if self.s not in allowed:
            self.discard_question()
            return result("I haven't authorized a budget increase or order. Review the cart and confirm the exact request.", "clarify")
        if not await self.current_question_cart(question):
            return result("The cart changed. Review it again.", "clarify")
        if isinstance(question, (CheckoutFirst, CheckoutSecond)):
            with d.transaction(False) as db:
                valid = checkout_capability_current(db, question)
            if not valid:
                self.discard_question()
                return result("That confirmation is no longer valid. Review this cart again.", "clarify")
        if isinstance(question, BudgetQuestion):
            with d.transaction(False) as db:
                valid = budget_capability_current(db, question)
            if not valid:
                self.discard_question()
                return result("That budget approval is no longer current. Review this cart again.", "clarify")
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
        choice = choice_reference(self.s)
        if choice is None:
            return result("Which dish would you like?", "clarify")
        options = self.mem.get("options", [])
        if choice.dish_id:
            did = choice.dish_id
            if did not in d.DISH:
                return result("I couldn't find that menu item. Please check its code.", "clarify")
            from_options = did in options
        else:
            idx = choice.index
            if idx is None or not options or idx >= len(options) or (choice.requires_two and len(options) != 2):
                return result("Which dish would you like?", "clarify")
            did, from_options = options[idx], True
        rules = self.mem.get("rules", {})
        spend = self.mem.get("options_spend") if from_options else None
        if spend is not None:
            rules = combine(rules, {"max_total": spend})
            self.mem["rules"] = rules
        args = {
            **self.scope,
            "dish_id": did,
            "quantity": self.mem.get("quantity", 1) if from_options else 1,
            "constraints": rules if self.mem.get("host") else None,
            "shared": choice.shared,
        }
        if from_options and self.mem.get("options_revision") is not None:
            args["expected_revision"] = self.mem["options_revision"]
        # An option set is a single selection presentation, not a durable
        # implicit source of further cart writes.
        self.retire_options()
        return await self.edit(args)

    async def continue_search(self, request):
        rules = self.mem.get("rules", {})
        additional = request.purpose == "additional"
        # Available remaining money is a price filter, never a new hard
        # whole-basket limit. Choosing an addition retains the original cap.
        browse_spend = request.limit if additional else request.browse_spend
        rules = combine(rules, {"max_total": browse_spend})
        whole_cap = rules.get("max_total")
        effective_cap = request.available if additional else whole_cap
        quantity = request.quantity
        filters = {
            "query": request.query,
            "cuisine": request.cuisine or None,
            "query_scope": "dish",
            "diet": rules.get("diet"),
            "allergens": rules.get("allergens"),
            "max_eta": rules.get("max_eta"),
            "max_price": effective_cap,
            "min_spice": request.min_spice,
            "max_spice": request.max_spice,
        }
        cart = await self.tool("view_cart", **self.scope)
        if not cart["ok"]:
            return result(cart["message"], "blocked")
        if (cart["cart_id"], cart["revision"]) != (request.cart, request.revision):
            return result("The cart changed. Review it again.", "clarify")
        self.mem["host"] = cart["host"]
        if additional:
            effective_cap = min(request.available, max(0, cart["budget"] - cart["total"]))
            filters["max_price"] = effective_cap

        async def gather(query):
            if request.restaurant:
                restaurants = [
                    r for r in d.REST.values()
                    if r["name"].casefold() == request.restaurant.casefold()
                ]
            else:
                found = await self.tool(
                    "search_restaurants",
                    **{**filters, "query": query},
                )
                restaurants = found.get("restaurants", [])
            rows = []
            seen = set()
            for r in restaurants[:4]:
                menu = await self.tool(
                    "get_menu",
                    restaurant_id=r["id"],
                    **{**filters, "query": query},
                )
                if not menu["ok"] or not menu["restaurant"]["is_open"]:
                    continue
                for dish in menu["dishes"]:
                    if effective_cap is not None and dish["price"] * quantity > effective_cap:
                        continue
                    if dish["name"] in seen:
                        continue
                    seen.add(dish["name"])
                    rows.append(
                        {
                            **dish,
                            "restaurant": menu["restaurant"]["name"],
                            "cuisine": menu["restaurant"]["cuisine"],
                        }
                    )
                if len(rows) >= 3:
                    break
            return rows[:3]

        rows = await gather(filters["query"])
        query = filters["query"]
        # A different dish is allowed only in response to an explicit offer
        # accepted by the customer. A failed refinement must keep its topic.
        if not rows and query and request.allow_other_dish:
            query = ""
            rows = await gather(query)
        previous = self.mem.get("last_search", {})
        frame = BrowseFrame(
            query=query,
            cuisine=request.cuisine or "",
            restaurant=request.restaurant or "",
            quantity=quantity,
            spend=whole_cap,
            spice="spicy" if request.min_spice else "mild" if request.max_spice is not None else "any",
            language=previous.get("language", "en"),
            lowest_total=min((dish["price"] * quantity for dish in rows), default=None),
        )
        self.mem["browse_context"] = frame.model_dump()
        self.mem["last_search"] = {**previous, "query": query}
        if not rows:
            self.mem.pop("options", None)
            self.mem.pop("options_revision", None)
            self.mem.pop("options_spend", None)
            message = (
                f"No additional item fits within the remaining ₹{effective_cap}. Your cart and limit are unchanged."
                if additional
                else "I still couldn’t find a matching option in your city under these restrictions. Would you like to change a filter?"
            )
            return result(message, "no_match")
        sky = await weather(self.user.profile["city"])
        for entry in rows:
            entry["why"] = []
        self.mem.update(
            options=[x["id"] for x in rows],
            quantity=quantity,
            options_revision=cart["revision"],
            options_spend=frame.spend,
        )
        msg = (
            "Yeh options kaise hain?"
            if self.mem.get("last_search", {}).get("language") == "hi"
            else "Here’s what I found. Which would you like?"
        )
        if additional:
            msg = f"These are possible additions within the remaining ₹{effective_cap}. Which would you like?"
        return result(msg, "options", options=rows, weather=sky)

    async def discover(self, state):
        self.retire_options()
        frame = BrowseFrame.load(self.mem.pop("browse_context", None))
        if requested_action(self.s) != "remove" and (clarification := self.restriction_clarification()):
            return clarification
        source = self.swap_answer[0].text if self.swap_answer else self.text
        followup = None if self.swap_answer or self.quantity_followup else refinement_kind(source)
        try:
            if self.swap_answer:
                ai = self.swap_answer[0].intent.model_copy(deep=True)
            else:
                ai = Intent()
                if self.live and not self.quantity_followup:
                    kwargs = {"user_id": None if self.evaluation else self.user.id}
                    if followup and frame:
                        kwargs["browse_context"] = frame.model_dump(exclude={"lowest_total"})
                    ai = await model_intent(self.text, self.usage, **kwargs)
                if followup and frame:
                    # The model sees the bounded context, but a filter-only
                    # follow-up has a deterministic, read-only interpretation.
                    # It cannot invent a dish, venue, action or price.
                    ai = refine(frame, source, followup)
                    if ai is None:
                        self.mem["browse_context"] = frame.model_dump()
                        return result("What price or other filter should I change for these options?", "clarify")
                elif followup and requires_context(source, followup):
                    return result("Which dish or cuisine should I look for, and with what filters?", "clarify")
                else:
                    ai = parse(source, ai)
                    if (
                        ai.mode == "search" and not followup
                        and requires_context(source, None)
                        and not has_explicit_topic(source, ai)
                    ):
                        # If an unsupported elliptical phrase has no explicit
                        # new topic, clarify rather than silently rerun a
                        # broad search and throw away the previous constraints.
                        if frame:
                            self.mem["browse_context"] = frame.model_dump()
                            return result("What price or other filter should I change for these options?", "clarify")
                        return result("Which dish or cuisine should I look for, and with what filters?", "clarify")
                    if (
                        frame and ai.mode == "order" and ambiguous_cart_reference(source)
                        and not has_explicit_topic(source, ai)
                    ):
                        self.mem["browse_context"] = frame.model_dump()
                        return result("Which dish from these options would you like? You can also change a filter.", "clarify")
                    if ai.mode == "search" and frame and not followup:
                        topic = (ai.query, ai.cuisine, ai.restaurant)
                        old_topic = (frame.query, frame.cuisine, frame.restaurant)
                        if any(topic) and tuple(x.casefold() for x in topic) == tuple(x.casefold() for x in old_topic):
                            if ai.spend is None:
                                ai.spend = frame.spend
                            if ai.spice == "any" and "any spice" not in self.s:
                                ai.spice = frame.spice
            # Only user-grounded, typed parameters may trigger a cart write.
            # Keep semantic inference for discovery, never for authorization.
            editing = quantity_operation(source)
            target_order = None
            allowed_dishes = None
            category_browse = False
            if negative_action(source) and not re.search(r"\b(?:show|find|suggest|list|options)\b", source.casefold()):
                return result("Okay, I won't change your cart. What would you like instead?", "clarify")
            if quantity_like(source) and editing is None and requested_action(source) == "quantity":
                return result("Please specify the item and a whole quantity to change.", "clarify")
            if ai.mode in ("order", "quantity", "swap", "remove") or editing or self.quantity_followup:
                # A deterministic interpretation preserves explicit restrictions
                # while discarding model-invented quantities, limits and targets.
                ai = parse(source, Intent())
            if ai.mode == "search" and (not followup or not frame):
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
            elif ai.mode == "order":
                target_order = ground_order(source, d.DISH, d.REST)
                ai.query = target_order.query
                ai.restaurant = target_order.restaurant
                ai.quantity = target_order.quantity
                ai.spend = target_order.spend
                allowed_dishes = target_order.dish_ids if not target_order.ranked else None
                # Rank only variants that match the explicit item; filters
                # inferred from words in a dish/venue must not erase it.
            elif ai.mode == "swap":
                ai.query, allowed_dishes = ground_replacement(source, d.DISH)
                ai.spend = order_spend(source)
            elif ai.mode == "quantity":
                if editing is None and not self.quantity_followup:
                    return result("Please specify the item and a whole quantity to change.", "clarify")
                ai.spend = order_spend(source)
            avoid = normalize(ai.allergens)
        except GroundingError as exc:
            return result(str(exc), "clarify")
        except ValueError:
            return result(
                "Please clarify the quantity or allergen before I change your cart.",
                "clarify",
            )
        is_search = ai.mode == "search"
        # A browse limit may be revised until the customer explicitly
        # selects or orders. Explicit order-wide restrictions and safety
        # constraints remain monotonic, including across new browse topics.
        action_cap = ai.spend
        persistent = combine(
            self.mem.get("rules", {}),
            {
                "diet": ai.diet,
                "allergens": avoid,
                "max_total": action_cap if ai.mode not in ("search", "clarify") else None,
                "max_eta": ai.minutes,
            },
        )
        self.mem["rules"] = persistent
        rules = combine(persistent, {"max_total": ai.spend}) if is_search else persistent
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
        self.reply_search = ai.mode == "search" and not avoid and not category_browse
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
        lines = [it for it in cart["items"] if it["mine"]]

        def norm(value):
            return " ".join(re.findall(r"\w+", value.casefold()))

        def line_matches(target):
            name = norm(target)
            return [
                item for item in cart["items"]
                if name and line_matches_target(item, target)
            ]

        target = cart_edit_target(source, ai.mode)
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
                    and quantity_request(self.text) is not None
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
            if ai.mode != "swap":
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
        if target_order and target_order.operation in (Operation.INCREMENT, Operation.SET_TOTAL):
            selected = [item for item in lines if item["dish_id"] in target_order.dish_ids]
            if len(selected) > 1 or (target_order.operation == Operation.INCREMENT and not selected):
                return result("Which existing item should I change? Use its exact name or code.", "clarify")
            if selected:
                line = selected[0]
                final = QuantityOperation(target_order.operation, "", target_order.quantity).final_quantity(line["quantity"])
                if not 1 <= final <= 100:
                    return result("Maximum quantity is 100.", "blocked")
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
        }
        restaurants = []
        target_id = None
        if ai.mode == "swap":
            old = d.DISH[line["dish_id"]]
            ai.quantity = line["quantity"]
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
                if not target["is_open"]:
                    return result(
                        f"{target['name']} is closed right now. Should I look for another option?",
                        "blocked",
                    )
                target_id = target["id"]
                restaurants = [{"id": target_id}]
            else:
                found = await self.tool(
                    "search_restaurants",
                    **filters,
                )
                restaurants = found["restaurants"]
        fav = set()
        if self.user.preferences.get("enabled", True):
            with d.transaction(False) as db:
                for order in db.scalars(
                    select(d.Order)
                    .where(d.Order.owner == self.user.id)
                    .order_by(d.Order.created.desc())
                    .limit(12)
                ):
                    if status(order)["status"] == "DELIVERED":
                        fav.update(
                            it["dish_id"]
                            for it in order.snapshot["items"]
                            if it["mine"] and not it["shared"]
                        )
        if "usual" in self.s and not fav:
            return result(
                "I don’t have a previous favourite yet. What should we try?", "clarify"
            )
        hour = datetime.now(timezone(timedelta(hours=5.5))).hour
        sky = await weather(self.user.profile["city"])
        choices = []
        restaurants.sort(
            key=lambda r: (
                not bool(fav.intersection(r.get("matching_dish_ids", []))),
                r.get("cuisine") != self.user.preferences.get("cuisine"),
                r.get("price", 0) > cart["budget"],
            )
        )
        for r in restaurants[: (2 if ai.mode == "order" else 4)]:
            menu = await self.tool(
                "get_menu",
                restaurant_id=r["id"],
                **filters,
            )
            if not menu["ok"] or not menu["restaurant"]["is_open"]:
                continue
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
                if "usual" in self.s and dish["id"] not in fav:
                    continue
                if (
                    rules.get("max_total") is not None
                    and dish["price"] * ai.quantity > rules["max_total"]
                ):
                    continue
                entry = {
                    **dish,
                    "restaurant": menu["restaurant"]["name"],
                    "cuisine": menu["restaurant"]["cuisine"],
                }
                score, why = rank(entry, self.user.preferences, fav, hour, sky)
                within = dish["price"] * ai.quantity <= cart["budget"]
                choices.append(
                    {**entry, "score": score + (20 if within else 0), "why": why}
                )
        choices.sort(key=lambda x: (-x["score"], x["eta_minutes"], x["id"]))
        if not choices and ai.mode == "swap":
            return result("No matching replacement here. Your item is unchanged.", "no_match")
        if not choices:
            self.mem.pop("options", None)
            self.mem.pop("options_revision", None)
            if is_search:
                self.mem["browse_context"] = BrowseFrame.from_intent(ai).model_dump()
            self.save_question(ReadOffer(
                **scope_fields(self.user, cart), purpose="browse", quantity=ai.quantity,
                browse_spend=ai.spend if is_search else rules.get("max_total"),
                allow_other_dish=not bool(followup and frame), query=ai.query,
                cuisine=ai.cuisine, restaurant=ai.restaurant,
                min_spice=search.get("min_spice"), max_spice=search.get("max_spice"),
            ))
            return result(
                "I couldn’t find a matching option in your city under these restrictions. "
                + ("Would you like to change a filter?" if followup and frame else "Would you like another dish?"),
                "no_match",
            )
        selected = []
        seen = set()
        for x in choices:
            if x["name"] not in seen:
                seen.add(x["name"])
                selected.append(x)
            if len(selected) == 3:
                break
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
            self.mem["browse_context"] = BrowseFrame.from_intent(ai, selected).model_dump()
        pick = selected[0]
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
        return result(msg, "options", options=selected, weather=sky)

    async def run(self):
        previous_reply = self.mem.pop("reply_context", None)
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
            and self.s not in ("cart", "view cart", "show cart", "show my cart")
        ):
            # A cart action, decline, unrelated command or completed order
            # ends the browse context. Existing exact option and approval
            # routing remains independently guarded.
            self.mem.pop("browse_context", None)
        if (
            replies.enabled()
            and self.live
            and not self.evaluation
            and final.get("phase") == "discover"
            and self.reply_search
            and not self.quantity_followup
            and not self.mem.get("unverified_restrictions")
            and not any(declared_food_restrictions(self.text))
        ):
            language = replies.reply_language(
                self.text, self.mem.get("last_search", {}).get("language"),
            )
            context = replies.discovery_context(answer, self.trace, language)
            if context is not None:
                remember = self.user.preferences.get("enabled", True)
                next_context = await replies.contextualize(
                    answer, self.usage, context,
                    previous_reply if remember else None, self.user.id,
                )
                if remember:
                    self.mem["reply_context"] = next_context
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
):
    key = d.digest(user.id + "|" + str(cart_id))
    with d.transaction() as db:
        db.scalar(select(d.User).where(d.User.id == user.id).with_for_update())
        chat = db.get(d.Chat, key)
        if not chat:
            chat = d.Chat(id=key, owner=user.id, state={}, busy=0, revision=0)
            db.add(chat)
        if chat.last_id == request_id:
            return chat.reply
        if chat.busy > d.now():
            raise d.Problem("BUSY", "Finish the previous message first.")
        chat.busy = d.now() + 90
        chat.revision += 1
        revision = chat.revision
        memory = dict(chat.state)
    reply = None
    try:
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app) if app else None,
                headers={"Authorization": "Bearer " + raw},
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
            )
            reply = await turn.run()
        return reply
    finally:
        with d.transaction() as db:
            chat = db.scalar(select(d.Chat).where(d.Chat.id == key).with_for_update())
            if revision == chat.revision:
                chat.busy = 0
                if reply:
                    chat.state = memory
                    chat.last_id = request_id
                    chat.reply = reply


async def stream(app, raw, user, text, request_id, cart_id):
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
                live=bool(os.getenv("GENIE_MODEL") or os.getenv("DEEPSEEK_API_KEY")),
            )
            for word in reply["text"].split(" "):
                await queue.put({"delta": word + " "})
                await asyncio.sleep(0.018)
            await queue.put({"done": reply})
        except Exception as e:
            log.exception("Chat request failed")
            await queue.put(
                {
                    "error": str(e)
                    if isinstance(e, d.Problem)
                    else "I couldn’t finish. Check your cart before retrying."
                }
            )
        finally:
            await queue.put(None)

    task = asyncio.create_task(produce())
    try:
        while (entry := await queue.get()) is not None:
            yield json.dumps(entry) + "\n"
    finally:
        if not task.done():
            task.cancel()
