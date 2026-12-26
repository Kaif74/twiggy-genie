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

from . import chat_replay as replay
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
from .food_declarations import correction_target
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
from .policy import group_browse_scope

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
        self.s = text.lower().strip(" \n.!?,")
        self.cart_id, self.request_id = cart_id, request_id
        self.notify = notify
        self.trace = []
        self.usage = {}
        self.live = live
        self.evaluation = evaluation
        self.raw, self.admission = raw, admission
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

    async def route(self, state):
        s = self.s
        # One-turn line clarification, never an approval and never replayed later.
        swap = self.mem.pop("swap_followup", None)
        self.swap_answer = None
        self.quantity_followup = self.mem.pop("quantity_followup", None)
        if s in YES or s in NO:
            # Food declarations are processed before the pending approval
            # route, even if the affirmative grammar expands in the future.
            problem = await self.record_food_restrictions()
            if problem:
                self.mem.pop("pending", None)
                self.mem.pop("continuation", None)
                return problem
            return {"phase": "approval"}
        self.mem.pop("pending", None)
        self.mem.pop("continuation", None)
        correction = correction_target(self.text)
        if s == "clear unverified restriction" or correction:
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
        problem = await self.record_food_restrictions()
        if problem:
            return problem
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
        if s in ("cart", "view cart", "show cart", "show my cart"):
            cart = await self.tool("view_cart", **self.scope)
            return result(f"Your cart totals ₹{cart['total']}.", "cart", cart=cart)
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
            def save_preferences(db, actor):
                u = db.scalar(
                    select(d.User).where(d.User.id == actor.id).with_for_update()
                    .execution_options(populate_existing=True)
                )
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
            return self.direct_write("preferences", {"command": self.text}, save_preferences)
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
        if swap:
            answer = re.sub(r"^(?:the|my)\s+|\s+please$", "", s)
            matches = [key for key, names in swap["lines"].items() if answer in names]
            if matches:
                if len(matches) != 1:
                    return result("Please specify a unique cart item.", "clarify")
                self.swap_answer = (swap, matches[0])
                return {"phase": "discover"}
            if re.fullmatch(r"d\d{4}", s):
                return result("That wasn't one of the swap choices.", "clarify")
        if self.quantity_followup and re.fullmatch(r"d\d{4}", s):
            # A bare code in a line clarification names that line; it is not add.
            return {"phase": "discover"}
        if choice_reference(s) is not None:
            if self.quantity_followup or swap:
                return result("Which cart item should I change? Use its exact name or code.", "clarify")
            return {"phase": "choice"}
        return {"phase": "discover"}

    async def approval(self, state):
        pending = self.mem.pop("pending", {})
        if self.s in NO:
            self.mem.pop("continuation", None)
            return result(
                "Okay. I haven’t placed an order. Your cart is still here.", "declined"
            )
        if clarification := self.restriction_clarification():
            self.mem.pop("continuation", None)
            return clarification
        if not pending:
            continuation = self.mem.pop("continuation", None)
            if continuation and self.s in YES:
                return await self.continue_search(continuation)
            return result(
                "What would you like me to confirm? Let’s review the cart first.",
                "clarify",
            )
        if pending["kind"] == "budget":
            return await self.edit(pending["args"])
        payload = pending["args"]
        answer = await self.tool("place_order", **payload, request_id=self.request_id)
        if answer.get("second_confirmation_id"):
            self.mem["pending"] = {
                "kind": "second",
                "args": {
                    **payload,
                    "second_confirmation_id": answer["second_confirmation_id"],
                },
            }
            return result(
                f"This order is over ₹2,000. Confirm once more to place it for ₹{answer['total']}?",
                "second",
                total=answer["total"],
            )
        if not answer["ok"]:
            return result(answer["message"], "blocked")
        self.mem.clear()
        self.mem["order"] = answer["order_id"]
        return result(
            f"Order placed for ₹{answer['total']}. I’ll show delivery updates here.",
            "order",
            order=answer,
        )

    async def review(self, state=None):
        self.mem.pop("continuation", None)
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
        self.mem["pending"] = {
            "kind": "preview",
            "args": {"confirmation_id": quote.pop("confirmation_id")},
        }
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
            self.mem.pop("continuation", None)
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
            self.mem.pop("continuation", None)
            self.mem["pending"] = {
                "kind": "budget",
                "args": {**args, "budget_approval": data["budget_challenge"]},
            }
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
            last = self.mem.get("last_search", {})
            self.mem["continuation"] = {
                "kind": "search",
                "limit": limit,
                "query": last.get("query", ""),
                "cuisine": last.get("cuisine", ""),
                "restaurant": last.get("restaurant", ""),
                "min_spice": last.get("min_spice"),
                "max_spice": last.get("max_spice"),
            }
            return result(
                f"That would cost ₹{data['proposed_total']}. I kept your cart unchanged. Should I find something within ₹{limit}?",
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
        self.mem.pop("options", None)
        self.mem.pop("options_revision", None)
        self.mem.pop("options_spend", None)
        return await self.edit(args)

    async def continue_search(self, request):
        rules = self.mem.get("rules", {})
        limit = request.get("limit")
        if limit is not None:
            rules = combine(rules, {"max_total": limit})
            self.mem["rules"] = rules
        # A no-match browse continuation must use the same effective filters,
        # even though the browse cap is not a persisted order restriction.
        browse_spend = request.get("browse_spend")
        rules = combine(rules, {"max_total": browse_spend})
        effective_cap = rules.get("max_total")
        quantity = self.mem.get("last_search", {}).get("quantity", 1)
        filters = {
            "query": request.get("query", ""),
            "cuisine": request.get("cuisine") or None,
            "query_scope": "dish",
            "diet": rules.get("diet"),
            "allergens": rules.get("allergens"),
            "max_eta": rules.get("max_eta"),
            "max_price": effective_cap,
            "min_spice": request.get("min_spice"),
            "max_spice": request.get("max_spice"),
        }
        cart = await self.tool("view_cart", **self.scope)
        if not cart["ok"]:
            return result(cart["message"], "blocked")
        self.mem["host"] = cart["host"]
        filters.update(cart_id=cart["cart_id"], expected_revision=cart["revision"], quantity=quantity)

        async def gather(query):
            if request.get("restaurant"):
                restaurants = [
                    r for r in d.REST.values()
                    if r["name"].casefold() == request["restaurant"].casefold()
                ]
            else:
                found = await self.tool(
                    "search_restaurants",
                    **{**filters, "query": query},
                )
                if not found["ok"]:
                    raise d.Problem(found["code"], found["message"])
                restaurants = found["restaurants"]
            rows = []
            seen = set()
            for r in restaurants[:4]:
                menu = await self.tool(
                    "get_menu",
                    restaurant_id=r["id"],
                    **{**filters, "query": query},
                )
                if not menu["ok"]:
                    raise d.Problem(menu["code"], menu["message"])
                if not menu["restaurant"]["is_open"]:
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

        query = filters["query"]
        try:
            rows = await gather(query)
            # A different dish is allowed only in response to an explicit offer
            # accepted by the customer. A failed refinement must keep its topic.
            if not rows and query and (limit is not None or request.get("allow_other_dish")):
                query = ""
                rows = await gather(query)
        except d.Problem as problem:
            for key in ("options", "options_revision", "options_spend"):
                self.mem.pop(key, None)
            return result(str(problem), "blocked")
        previous = self.mem.get("last_search", {})
        frame = BrowseFrame(
            query=query,
            cuisine=request.get("cuisine") or "",
            restaurant=request.get("restaurant") or "",
            quantity=quantity,
            spend=browse_spend if limit is None else effective_cap,
            spice="spicy" if request.get("min_spice") else "mild" if request.get("max_spice") is not None else "any",
            language=previous.get("language", "en"),
            lowest_total=min((dish["price"] * quantity for dish in rows), default=None),
        )
        self.mem["browse_context"] = frame.model_dump()
        self.mem["last_search"] = {**previous, "query": query}
        if not rows:
            self.mem.pop("options", None)
            self.mem.pop("options_revision", None)
            self.mem.pop("options_spend", None)
            return result(
                "I still couldn’t find a matching option in your city under these restrictions. Would you like to change a filter?",
                "no_match",
            )
        sky = await weather(d.REST[rows[0]["restaurant_id"]]["city"])
        latest = await self.tool("view_cart", **self.scope)
        if not latest["ok"] or latest["closed"] or latest["revision"] != cart["revision"]:
            for key in ("options", "options_revision", "options_spend"):
                self.mem.pop(key, None)
            return result(latest.get("message") or "The cart changed. Review it again.", "blocked")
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
        return result(msg, "options", options=rows, weather=sky)

    async def discover(self, state):
        self.mem.pop("options", None)
        self.mem.pop("options_revision", None)
        self.mem.pop("options_spend", None)
        frame = BrowseFrame.load(self.mem.pop("browse_context", None))
        if requested_action(self.s) != "remove" and (clarification := self.restriction_clarification()):
            return clarification
        source = self.swap_answer[0]["text"] if self.swap_answer else self.text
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
        followup = None if self.swap_answer or self.quantity_followup else refinement_kind(source)
        try:
            if self.swap_answer:
                ai = Intent.model_validate(self.swap_answer[0]["intent"])
            else:
                ai = Intent()
                if self.live:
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
        if self.quantity_followup and target is None:
            answer = re.sub(r"^(?:the|my)\s+", "", self.s)
            answer = re.sub(r"\s+please$", "", answer)
            if line_matches(answer):
                if self.quantity_followup["revision"] != cart["revision"]:
                    return result("The cart changed. Review it again.", "clarify")
                ai.mode = "quantity"
                ai.quantity = self.quantity_followup["quantity"]
                double = self.quantity_followup.get("double", False)
                increment = self.quantity_followup.get("increment", False)
                target = answer
                self.mem["last_search"] = {**previous, "quantity": ai.quantity}
            elif not re.match(
                r"^(?:order|add|get me|i want|show|find|search|suggest|something)\b",
                self.s,
            ):
                return result("Which cart item? Use its exact name.", "clarify")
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
                if (pending["cart"], pending["revision"]) != (cart["cart_id"], cart["revision"]):
                    return result("The cart changed. Review it again.", "clarify")
                selected = [item for item in lines if item["line_id"] == line_id]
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
                if ai.mode == "swap" and len(selected) > 1:
                    self.mem["swap_followup"] = {
                        "cart": cart["cart_id"], "revision": cart["revision"],
                        "intent": ai.model_dump(), "text": source,
                        "lines": {it["line_id"]: [it["name"].casefold(), it["dish_id"].casefold()] for it in selected},
                    }
                    options = ", ".join(f"{it['name']} ({it['dish_id']})" for it in selected)
                    return result(f"Which item should I swap? {options}", "clarify")
                if (
                    not target
                    and ai.mode == "quantity"
                    and quantity_request(self.text) is not None
                    and len(lines) > 1
                ):
                    self.mem["quantity_followup"] = {
                        "quantity": ai.quantity, "revision": cart["revision"],
                        "double": double, "increment": increment,
                    }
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
            "cart_id": cart["cart_id"],
            "expected_revision": cart["revision"],
            "quantity": ai.quantity,
        }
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
                found = await self.tool(
                    "search_restaurants",
                    **filters,
                )
                if not found["ok"]:
                    return result(found["message"], "blocked")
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
        sky = None
        sky_loaded = False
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
            if not menu["ok"]:
                return result(menu["message"], "blocked")
            if not menu["restaurant"]["is_open"]:
                if target_id:
                    return result(
                        f"{menu['restaurant']['name']} is closed right now. Should I look for another option?",
                        "blocked",
                    )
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
            self.mem["continuation"] = {
                "kind": "search",
                "limit": None,
                "browse_spend": ai.spend if is_search else rules.get("max_total"),
                "allow_other_dish": not bool(followup and frame),
                "query": ai.query,
                "cuisine": ai.cuisine,
                "restaurant": ai.restaurant,
                "min_spice": search.get("min_spice"),
                "max_spice": search.get("max_spice"),
            }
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
    admission=None,
):
    if admission is None:
        admission = replay.reserve(raw, user, text, request_id, cart_id)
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
    return reply


async def emit_text(reply, queue):
    for word in reply["text"].split(" "):
        await queue.put({"delta": word + " "})
        await asyncio.sleep(0.018)


async def stream(app, raw, user, text, request_id, cart_id, admission=None):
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
                admission=admission,
                live=bool(os.getenv("GENIE_MODEL") or os.getenv("DEEPSEEK_API_KEY")),
            )
            replay.delivery(raw, user, request_id, cart_id)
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
                    entry.update(replay.delivery(raw, user, request_id, cart_id))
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
