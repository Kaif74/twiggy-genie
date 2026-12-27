"""P6 pure read-only activation gate and lossless legacy browse bridge.

Default mode is legacy/OFF. This module only maps validated read plans,
clarifications, acknowledgements and nonfinancial declines into typed inert
commands; it never writes, executes commerce/tools, calls providers/network,
creates capabilities or imports production DB/agent/browse modules.
"""

from __future__ import annotations

import os
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from genie.browse_ranking import cheapest_patch, cheapest_topic_residue, rating_patch
from genie.cart_actions import quantity_like
from genie.cart_actions import subject as literal_subject
from genie.duration import parse_duration
from genie.money import normalize_money_text, parse_browse_quantity, parse_money
from genie.read_topics import (
    _CATALOG_SUBJECTS,
    _DIRECT_DESCRIPTIONS,
    _MODEL_DESCRIPTIONS,
    _has,
    _unknown_residue,
    explicit_generic,
    words,
)
from genie.state_resolver import Resolution, resolve_state
from genie.turn_context import (
    MAX_MONEY,
    BrowseState,
    BudgetQuestionV2,
    CheckoutFirstV2,
    CheckoutSecondV2,
    ImmutableTurnContext,
    OperationOrigin,
    ReadOfferV2,
    _digest_json,
    literal_budget_claims,
    validate_internal,
)

ENV_MODE = "GENIE_TURN_READS"
REASON_RE = r"^[a-z][a-z0-9_]*$"


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False,
        revalidate_instances="always",
    )


class UnsupportedLegacyFilter(ValueError):
    def __init__(self, reason, required_field):
        self.reason = reason
        self.required_field = required_field
        super().__init__(reason)


def read_mode(environ=None) -> Literal["legacy", "shadow", "active"]:
    env = os.environ if environ is None else environ
    value = env.get(ENV_MODE, "legacy")
    if value == "active":
        return "active"
    if value == "shadow":
        return "shadow"
    return "legacy"


def read_activation_enabled(environ=None) -> bool:
    return read_mode(environ) == "active"


def _checked_browse(browse):
    if not isinstance(browse, BrowseState):
        raise TypeError("A projected BrowseState is required.")
    return validate_internal(BrowseState, browse)


def _legacy_provenance(browse: BrowseState) -> dict:
    allowed = {
        "query", "cuisine", "restaurant", "spend", "money", "add_on",
        "quantity", "spice", "min_spice", "max_spice", "min_dish_rating",
        "min_restaurant_rating", "rating_pending", "exclude_cheapest",
        "minutes", "diet", "city", "history_mode", "exclude_last",
        "excluded_restaurant", "excluded_dish",
    }
    result = {}
    for entry in browse.provenance:
        if entry.slot in allowed:
            result[entry.slot] = entry.source
        elif entry.slot == "ranking" and "exclude_cheapest" not in result:
            result["exclude_cheapest"] = entry.source
    return result


def legacy_browse_task(browse: BrowseState | None) -> dict | None:
    """Map projected browse state to the exact legacy BrowseTask shape.

    Exclusive integer INR bounds are normalized exactly once. Filters the
    frozen legacy shape cannot express raise UnsupportedLegacyFilter instead
    of silently dropping or rounding them.
    """
    if browse is None:
        return None
    browse = _checked_browse(browse)
    if browse.dish_type is not None:
        raise UnsupportedLegacyFilter("legacy_bridge_unsupported_filter", "diet")
    if browse.max_dish_rating is not None or browse.max_restaurant_rating is not None:
        raise UnsupportedLegacyFilter("legacy_bridge_unsupported_filter", "rating")
    if browse.ranking_mode not in (None, "default"):
        raise UnsupportedLegacyFilter("legacy_bridge_unsupported_filter", "subject")
    if browse.minimum_minutes is not None:
        raise UnsupportedLegacyFilter("legacy_bridge_unsupported_filter", "time")

    if browse.minutes is not None and browse.maximum_minutes is not None and browse.minutes != browse.maximum_minutes:
        raise UnsupportedLegacyFilter("conflicting_duration_bounds", "time")
    if browse.excluded_cheapest_price is not None and not browse.exclude_cheapest:
        raise UnsupportedLegacyFilter("conflicting_ranking_floor", "subject")
    if (browse.spice == "spicy" and browse.max_spice is not None and browse.max_spice < 4) or (
        browse.spice == "mild" and browse.min_spice is not None and browse.min_spice > 2
    ):
        raise UnsupportedLegacyFilter("conflicting_spice_bounds", "subject")

    max_minutes = (
        browse.maximum_minutes
        if browse.maximum_minutes is not None
        else browse.minutes
    )
    if max_minutes is not None and not (0 <= max_minutes <= 1440):
        raise UnsupportedLegacyFilter("legacy_bridge_unsupported_filter", "time")

    spend = browse.spend
    add_on = browse.add_on
    money = None
    if browse.money is not None:
        source = browse.money
        if browse.spend is not None and (
            source.scope != "total" or source.maximum is None or browse.spend != source.maximum
        ):
            raise UnsupportedLegacyFilter("conflicting_spend_bounds", "money")
        minimum = source.minimum
        maximum = source.maximum
        if minimum is not None and not source.minimum_inclusive:
            minimum += 1
        if maximum is not None and not source.maximum_inclusive:
            maximum -= 1
        if maximum is not None and maximum < 0:
            raise UnsupportedLegacyFilter("empty_money_interval", "money")
        if minimum is not None and minimum > MAX_MONEY:
            raise UnsupportedLegacyFilter("money_overflow", "money")
        if minimum is not None and maximum is not None and minimum > maximum:
            raise UnsupportedLegacyFilter("empty_money_interval", "money")
        money = {
            "minimum": minimum,
            "maximum": maximum,
            "scope": source.scope,
        }
        spend = maximum if source.scope == "total" else None
        if source.scope == "remaining":
            add_on = True
    return {
        "query": browse.query,
        "topic_status": browse.topic_status,
        "cuisine": browse.cuisine,
        "restaurant": browse.restaurant,
        "spend": spend,
        "money": money,
        "add_on": add_on,
        "quantity": browse.quantity,
        "spice": browse.spice,
        "language": browse.language,
        "lowest_total": browse.lowest_total,
        "minutes": max_minutes,
        "min_spice": browse.min_spice,
        "max_spice": browse.max_spice,
        "min_dish_rating": (
            None if browse.min_dish_rating is None else float(browse.min_dish_rating)
        ),
        "min_restaurant_rating": (
            None if browse.min_restaurant_rating is None
            else float(browse.min_restaurant_rating)
        ),
        "rating_pending": browse.rating_pending,
        "exclude_cheapest": browse.exclude_cheapest,
        "excluded_cheapest_price": browse.excluded_cheapest_price,
        "diet": browse.diet,
        "city": browse.city,
        "restaurant_id": browse.restaurant_id,
        "excluded_restaurant": browse.excluded_restaurant,
        "excluded_dish": browse.excluded_dish,
        "history_mode": browse.history_mode,
        "exclude_last": browse.exclude_last,
        "venues": list(browse.venues),
        "provenance": _legacy_provenance(browse),
    }


def _history_dependent(browse: BrowseState | None) -> bool:
    return bool(
        browse is not None
        and (
            browse.history_mode is not None
            or browse.exclude_last
        )
    )


def _literal_read_filter_issue(resolution: Resolution, ctx: ImmutableTurnContext, payload: dict) -> str | None:
    """Cross-check a typed read proposal against the established pure parsers.

    The bridge is deliberately not a second conversational parser. When the
    current literal role cannot be independently represented by the legacy
    read shape (including a model's unsupported or contradictory correction),
    return an inert clarification and retain the established path.
    """
    text = normalize_money_text(resolution.original_text)
    act = resolution.proposal.acts[0]
    patches = getattr(act, "patches", None)
    prior = ctx.browse_context
    plan = resolution.decision.browse
    # Existing pure role classifiers remove rating/duration spans before price
    # parsing so ETA, stars or quantity cannot donate rupees.
    rating = rating_patch(text, pending=prior.rating_pending if prior else None)
    duration = parse_duration(text)
    money = parse_money(rating.residue)
    quantity = parse_browse_quantity(rating.residue)
    cheapest, cheapest_error = cheapest_patch(text)

    def patch(name):
        return getattr(patches, name, None) if patches is not None else None

    def changed(name):
        value = patch(name)
        return value is not None and value.kind != "keep"

    def set_value(name):
        value = patch(name)
        return value.value if value is not None and value.kind == "set" else None

    # Budget-as-browse is the explicit search-budget scope only, not a saved
    # cap or group/order mutation. P2 already proved the literal budget claim.
    budget_scope, _, budget_amount = literal_budget_claims(text)
    explicit_browse_budget = act.kind == "budget_change" and budget_scope == "browse_filter" and budget_amount is not None
    if explicit_browse_budget:
        if payload["money"] is None or payload["money"]["maximum"] != budget_amount:
            return "money"
    elif money.error:
        return "money"
    elif money.money is not None:
        actual = payload["money"]
        if actual is None or actual["scope"] != money.money.scope:
            return "money"
        for field in ("minimum", "maximum"):
            literal = getattr(money.money, field)
            if literal is not None and actual[field] != literal:
                return "money"
            if literal is None and changed("money"):
                # A refinement preserves the other admitted bound; a new
                # explicit browse cannot invent one from an unrelated task.
                old = legacy_browse_task(prior)["money"] if prior is not None and act.kind == "refine" else None
                expected = old[field] if old is not None and old["scope"] == actual["scope"] else None
                if actual[field] != expected:
                    return "money"
        authored = set_value("money")
        if authored is not None:
            # A quote which is only an exact amount is allowed, but it must
            # belong to a literal bound of the proposed typed role.
            quote = normalize_money_text(patch("money").evidence.quote)
            selected = parse_money(quote)
            if selected.money is None:
                selected = parse_money("at most " + quote)
                if selected.money is None or selected.money.maximum not in (authored.minimum, authored.maximum):
                    return "money"
            elif not selected.explicit_comparator:
                if selected.money.maximum not in (authored.minimum, authored.maximum):
                    return "money"
            elif any(
                getattr(selected.money, field) is not None and getattr(selected.money, field) != actual[field]
                for field in ("minimum", "maximum")
            ):
                return "money"
    elif set_value("money") is not None or changed("money") and not re.search(r"\b(?:any price|no (?:price|budget) limit|remove (?:the )?(?:price|budget) filter)\b", text):
        return "money"

    if duration.error:
        return "time"
    if duration.maximum is not None:
        if payload["minutes"] != duration.maximum:
            return "time"
        if set_value("duration") is not None:
            evidence_text = patch("duration").evidence.quote
            selected_duration = parse_duration(evidence_text)
            if selected_duration.maximum is None:
                selected_duration = parse_duration(evidence_text + " minutes")
            if selected_duration.maximum != duration.maximum:
                return "time"
    elif set_value("duration") is not None or changed("duration") and not re.search(r"\b(?:any delivery time|no time limit|remove (?:the )?time filter)\b", text):
        return "time"

    if rating.error:
        return "rating"
    if rating.mentioned:
        key = "min_restaurant_rating" if rating.subject == "restaurant" else "min_dish_rating"
        if rating.minimum is None or payload[key] != rating.minimum:
            return "rating"
        other = "min_dish_rating" if key == "min_restaurant_rating" else "min_restaurant_rating"
        if payload[other] is not None and (prior is None or getattr(prior, other) != payload[other]):
            return "rating"
        for name in ("rating", "dish_rating", "restaurant_rating"):
            if set_value(name) is not None:
                evidence = rating_patch(normalize_money_text(patch(name).evidence.quote), pending=rating.subject)
                if evidence.minimum != rating.minimum or evidence.subject != rating.subject:
                    return "rating"
    elif any(set_value(name) is not None for name in ("rating", "dish_rating", "restaurant_rating")) or any(changed(name) for name in ("rating", "dish_rating", "restaurant_rating")) and not re.search(
        r"\b(?:any rating|no rating (?:limit|filter)|remove (?:the )?rating filter)\b", text,
    ):
        return "rating"

    if quantity.error:
        return "quantity"
    if quantity.explicit and quantity.quantity is not None:
        if payload["quantity"] != quantity.quantity:
            return "quantity"
        if set_value("quantity") is not None:
            quote = patch("quantity").evidence.quote
            evidence = parse_browse_quantity(quote)
            if evidence.quantity is None:
                evidence = parse_browse_quantity("quantity of " + quote)
            if evidence.quantity != quantity.quantity:
                return "quantity"
    elif set_value("quantity") is not None and (
        plan.quantity != 1 or (prior is not None and prior.quantity != 1)
    ) or changed("quantity") and set_value("quantity") is None and not re.search(
        r"\b(?:reset (?:the )?quantity|one item|single item)\b", text,
    ):
        return "quantity"

    # A bare literal filter must never invent or replace a food topic. Use the
    # existing semantic residue classifier rather than a competing NLU path.
    numeric = money.money is not None or duration.maximum is not None or rating.mentioned or quantity.explicit
    if numeric:
        residue = money.residue if money.money is not None else rating.residue
        residue = parse_duration(residue).masked()
        if not _unknown_residue(residue, explicit_eta=duration.maximum is not None):
            expected_topic = (
                (prior.query, prior.cuisine, prior.restaurant, prior.topic_status)
                if prior is not None and not explicit_generic(residue) else ("", "", "", "resolved")
            )
            if (plan.query, plan.cuisine, plan.restaurant, plan.topic_status) != expected_topic:
                return "subject"
    if cheapest_error:
        return "subject"
    if cheapest is not None and payload["exclude_cheapest"] is not cheapest:
        return "subject"
    if changed("ranking") and cheapest is None:
        # No supported literal ranking transition can be proven here.
        return "subject"
    if re.search(r"\bspice(?: level)?\s*(?:(?:at least|at most|under|over|above|below|exactly)\s*)?[0-9]", text):
        # The established numeric spice parser is currently production-bound.
        return "subject"
    if re.search(r"\b(?:mild|spicy)\b", text) and not changed("spice"):
        if re.search(r"\bmild\b", text) and (payload["max_spice"] is None or payload["max_spice"] > 2):
            return "subject"
        if re.search(r"\bspicy\b", text) and (payload["min_spice"] is None or payload["min_spice"] < 4):
            return "subject"
    if changed("spice"):
        # Numeric spice extraction currently lives in the production browse
        # implementation (not a pure helper); keep it on that established path
        # rather than import database state or duplicate the numeric grammar.
        value = set_value("spice")
        if value is None:
            if not re.search(r"\b(?:any spice|no spice preference|remove (?:the )?spice filter)\b", text):
                return "subject"
        elif value.minimum is not None or value.maximum is not None or value.level not in ("mild", "spicy") or not re.search(
            rf"\b{value.level}\b", text,
        ):
            return "subject"
    return None


# Only complete bounded reply phrases are accepted here. The production
# conversation/pending engine retains all other meanings, including compound
# commands, checkout confirmation and unresolved policy declarations.
_READ_ACCEPT = re.compile(r"^(?:yes(?: please)?(?: do it)?|haan|ha|haan kar ?do|ha kar ?do|हाँ|हां|हाँ कर दो|sure|go ahead|ok(?:ay)?)$")
_READ_DECLINE = re.compile(r"^(?:no|nope|stop|no thanks|nahi|nahin|नहीं|नही|mat karo|मत करो|don\'t do it|no don\'t do it|not now|no cancel it|cancel checkout|don\'t place it)$")
_GREETING = re.compile(r"^(?:hi|hello|hey|namaste|नमस्ते)(?:\s+(?:genie|there))?$")
# A conventional salutation before an explicit read is not a food topic.
# Strip only this bounded prefix, never arbitrary unknown topic words. Policy
# and polarity checks still see the complete original utterance.
_READ_INTRO = re.compile(r"^\s*(?:hi|hello|hey|namaste|नमस्ते)(?:\s+genie)?[\s,!.?:]+(?=\S)")
# Conservative read boundary, not a parser for write authorization. These
# explicit cart/action cues must stay on the established path even if a model
# proposes a valid-looking browse subject. An order noun in ordinary price or
# owned-history questions is not a verb ("my last order", "total order price").
_READ_WRITE_CUE = re.compile(
    r"\bcheckout\b"
    r"|\b(?:clear|empty|view|show|review)\s+(?:(?:my|our|the|this)\s+)?(?:cart|basket)\b"
    r"|\b(?:cart|basket)\s+(?:me|mein|mai)\s+(?:daal|dal|dalo|daalo|rakh)\b"
    r"|\b(?:add|order|remove|swap|replace)\b[^.!?;,]{0,70}\b(?:kar\s*(?:do|dena)|karo|kardo|kardena)\b"
    r"|(?<![\w\u0900-\u097f])(?:जोड़ो|जोड़\s*दो|हटाओ|हटा\s*दो|मंगाओ|मंगा\s*दो|"
    r"खरीदो|खरीद\s*लो|ऑर्डर\s*(?:करो|कर\s*दो)|कार्ट\s*(?:खाली\s*करो|में\s*डाल\s*दो))"
    r"(?![\w\u0900-\u097f])"
)
# Check every action-shaped word, rather than enumerating possible polite
# command prefixes. Only the same occurrence inside a bounded, provably read
# phrase is exempt. A second cart verb anywhere in a compound turn is still
# a reason to stay on the legacy path.
_READ_ACTION_WORD = re.compile(r"\b(?:add(?:ing)?|remove|removing|swap(?:ping)?|replace|replacing|buy(?:ing)?|purchase|order(?:ing)?)\b")
_READ_OPTIONS_ACTION = re.compile(
    r"\b(?:options?|choices?|suggestions?|dishes)\s+(?:to\s+|(?:(?:that|which)\s+)?(?:i|we)\s+(?:can|could)\s+)(?:add|order|buy)\b"
)
_READ_QUESTION_ACTION = re.compile(
    r"(?:^|[.!?;,]\s*)\s*(?:what|which)\b[^.!?;,]{0,70}?\b(?:can|could)\s+(?:i|we)\s+(?P<action>add|order|buy)\b"
)
_READ_PRICE_ORDER_NOUN = re.compile(
    r"\b(?:(?:for|per)\s+(?:(?:the|my|our|this)\s+)?(?:(?:whole|entire|total)\s+)?order|"
    r"(?:whole|entire|total)\s+order)\b"
)
_READ_HISTORY_ORDER_NOUN = re.compile(r"\b(?:(?:usual|regular|last|previous|favou?rite|go[- ]to)\s+order|order\s+history)\b")
_READ_REMOVE_FILTER = re.compile(r"\bremove\s+(?:the\s+)?(?:price|budget|time|rating|spice|diet)\s+filter\b")
_READ_GET_PHRASE = re.compile(r"\bget me\b")


def _explicit_read_write_cue(text, act_kind):
    if _READ_WRITE_CUE.search(text):
        return True
    after_greeting = _READ_INTRO.sub("", text, count=1)
    if quantity_like(after_greeting):
        return True

    allowed = []
    # Do not grant an unrelated browse model the history-noun exception.
    if act_kind == "read_history":
        allowed.extend(match.span() for match in _READ_HISTORY_ORDER_NOUN.finditer(text))
    elif act_kind in ("browse", "refine", "budget_change"):
        for pattern in (_READ_OPTIONS_ACTION, _READ_REMOVE_FILTER):
            allowed.extend(match.span() for match in pattern.finditer(text))
        # The question's subject may itself contain a separate cart verb.
        # Exempt only the interrogative verb, not the whole matched phrase.
        allowed.extend(match.span("action") for match in _READ_QUESTION_ACTION.finditer(text))
        # Only a valid literal price constraint can exempt an order noun.
        # "Order history" or an isolated "order" is not a price modifier.
        money = parse_money(text)
        if money.money is not None and not money.error:
            allowed.extend(match.span() for match in _READ_PRICE_ORDER_NOUN.finditer(text))
    for match in _READ_ACTION_WORD.finditer(text):
        if not any(lo <= match.start() and match.end() <= hi for lo, hi in allowed):
            return True

    # "Get me dessert options" is a read; an unqualified "get me a dosa"
    # belongs with the established exact cart/choice route. The read word must
    # be in the same clause, not a later compound instruction.
    for match in _READ_GET_PHRASE.finditer(text):
        clause = re.split(r"[.!?;,]|\b(?:and then|and|then|aur|phir)\b", text[match.end():], maxsplit=1)[0]
        if not re.search(r"\b(?:options?|choices?|menu|suggestions?)\b", clause):
            return True
    return False


_ACK = re.compile(r"^(?:thank(?:s| you)(?: so much)?|great|nice|cool|good|sounds good|alright|ok(?:ay)?|badhiya(?: hai)?|achha|acha|theek hai|thik hai|ठीक है|बहुत बढ़िया|बढ़िया|धन्यवाद|h+m+|mm-hmm|uh-huh)(?:\s+(?:thanks|please|ok(?:ay)?))?$")
# This is a conservative routing boundary, not an allergen/restriction parser.
# Any recognized safety declaration stays with the existing policy engine.
_POLICY_CUE = re.compile(
    r"\b(?:allerg\w*|intoleran\w*|can(?:not|'t) eat|can't have|must avoid|"
    r"cannot have|not eat|avoid|without|free from|bina|dairy[- ]free|nut[- ]free|gluten[- ]free|"
    r"i am (?:vegetarian|vegan|jain)|i'm (?:vegetarian|vegan|jain))\b"
    r"|\b(?:no|not)\s+(?:any\s+)?(?:peanuts?|nuts?|dairy|milk|eggs?|gluten|wheat|soy|shellfish|sesame|cashews?|onion|garlic)\b"
    r"|\b(?:doodh|dudh|moongfali|anda|ande|til|kaju|peanuts?|dairy|milk|eggs?)\s+(?:nahi|nahin|mat)\b"
    r"|एलर्जी|एलरजी|शाकाहारी|वीगन|बिना"
)
_HISTORY = {
    "usual": r"\b(?:usual|regular order|go-to|go to)\b",
    "last": r"\b(?:last order|previous order|last time)\b",
    "favorite": r"\b(?:favou?rite|favou?rites)\b",
    "untried": r"\b(?:untried|never tried|haven't tried|have not tried|not tried before)\b",
    "unspecified": r"\b(?:order history|past orders|previous orders)\b",
}


def _grounded_topic(text: str, query: str, cuisine: str) -> bool:
    topic = words(query or cuisine)
    if not topic:
        return False
    # Existing pure topic predicates cover explicit alias/description evidence
    # without any catalogue/provider access. They don't grant authority to
    # restaurant descriptions or a model-invented subject.
    def consumed(*patterns):
        remainder = text
        for pattern in patterns:
            remainder = re.sub(pattern, " ", remainder)
        return not _unknown_residue(remainder)

    for pattern, alias_query, alias_cuisine in _DIRECT_DESCRIPTIONS:
        if words(alias_query or alias_cuisine) == topic and _has(text, pattern):
            return consumed(pattern)
    for first, second, canonical in _MODEL_DESCRIPTIONS:
        if query and words(canonical) == topic and _has(text, first) and _has(text, second):
            return consumed(first, second)
    for pattern, alias in _CATALOG_SUBJECTS:
        if query and words(alias) == topic and _has(text, pattern):
            return consumed(pattern)
    dessert = r"\b(?:desserts?|sweet(?:s| food)?|meetha|mitha|mithai)\b|मीठा|मिठाई"
    if cuisine == "Desserts" and _has(text, dessert):
        return consumed(dessert)
    return _has(words(text), rf"\b{re.escape(topic)}\b") and consumed(rf"\b{re.escape(topic)}\b")


def _unconsumed_negative_read(text: str, act, ctx: ImmutableTurnContext) -> bool:
    # Remove only recognized literal constraint spans using existing pure
    # parsers. A negated price/ranking constraint is not a negated subject.
    residue = cheapest_topic_residue(text)
    prior = ctx.browse_context
    residue = rating_patch(residue, pending=prior.rating_pending if prior else None).residue
    residue = parse_duration(residue).masked()
    money = parse_money(residue)
    if money.money is not None:
        residue = money.residue
    if act.kind == "read_history" and act.scope == "untried":
        # This particular affirmative history search has negative morphology.
        residue = re.sub(r"\b(?:never tried|haven't tried|have not tried|not tried before)\b", " ", residue)
    return bool(re.search(
        r"\b(?:don't|dont|do not|not|never|no|other than|instead of|except|excluding|anything but|"
        r"rather than|nahi|nahin|nai|mat)\b|नहीं|नही|मत",
        residue,
    ))


def _semantic_read_issue(resolution: Resolution, ctx: ImmutableTurnContext) -> str | None:
    original = resolution.original_text
    text = normalize_money_text(original)
    reply = literal_subject(original).replace(",", " ")
    reply = " ".join(reply.split())
    act = resolution.proposal.acts[0]
    decision = resolution.decision
    if _POLICY_CUE.search(text):
        return "scope"
    if decision.kind == "ack":
        if decision.ack_kind == "decline":
            return None if _READ_DECLINE.fullmatch(reply) else "confirmation"
        if decision.ack_kind == "greeting":
            return None if _GREETING.fullmatch(reply) else "subject"
        if decision.ack_kind == "acknowledge":
            if isinstance(ctx.pending, ReadOfferV2) and _READ_ACCEPT.fullmatch(reply):
                return "confirmation"
            return None if _ACK.fullmatch(reply) else "subject"
        # Cart/review requests are not an acknowledgement capability.
        return "scope"
    if decision.kind != "read_plan":
        return None
    if _explicit_read_write_cue(text, act.kind):
        return "scope"
    if _unconsumed_negative_read(text, act, ctx):
        return "subject"
    if decision.reason == "read_offer_accepted":
        return None if act.kind == "pending_answer" and act.decision == "accept" and _READ_ACCEPT.fullmatch(reply) else "confirmation"
    if decision.reason == "read_history":
        # The frozen ReadHistoryAct has no venue selector. A grounded history
        # mode does not establish the requested venue; leave qualified history
        # to the existing owned-history resolver instead of widening it.
        if re.search(r"\b(?:from|at)\s+\S", text):
            return "scope"
        modes = {mode for mode, pattern in _HISTORY.items() if _has(text, pattern)}
        selected = {mode for mode, pattern in _HISTORY.items() if _has(normalize_money_text(act.evidence.quote), pattern)}
        return None if act.kind == "read_history" and modes == selected == {act.scope} else "scope"
    if act.kind not in ("browse", "refine", "budget_change"):
        return "subject"
    if reply in ("cart", "view cart", "show cart", "show my cart", "review order", "review my order", "checkout"):
        return "scope"
    plan = decision.browse
    prior = ctx.browse_context
    patches = getattr(act, "patches", None)
    if plan is None:
        return "subject"
    residue = rating_patch(cheapest_topic_residue(text), pending=prior.rating_pending if prior else None).residue
    residue = parse_duration(residue).masked()
    numeric = parse_money(residue)
    if numeric.money is not None:
        residue = numeric.residue
    if act.kind == "budget_change":
        return None  # exact literal scope/amount already proved in P2 and numeric gate

    explicit_venue = getattr(patches, "venue", None) if patches is not None else None
    venue_changed = explicit_venue is not None and explicit_venue.kind != "keep"
    inherited_venue = prior.restaurant if prior is not None and act.kind == "refine" else ""
    venue_mentioned = bool(re.search(r"\b(?:from|at)\s+(?!(?:restaurants?|venues?)\b)[a-z\u0900-\u097f]", residue))
    if re.search(r"\b(?:not|except|excluding|avoid)\s+(?:from|at)\b", residue):
        return "subject"
    if plan.restaurant:
        venue_name = words(plan.restaurant)
        grounded_venue = _has(words(residue), rf"\b{re.escape(venue_name)}\b")
        if venue_changed or plan.restaurant != inherited_venue or venue_mentioned:
            if not grounded_venue or not (venue_mentioned or re.search(r"\b(?:restaurant|cafe|bistro|kitchen)\b", residue)):
                return "subject"
            if venue_changed and explicit_venue.kind == "set" and not _has(
                words(explicit_venue.evidence.quote), rf"\b{re.escape(venue_name)}\b"
            ):
                return "subject"
        if grounded_venue:
            residue = re.sub(rf"\b{re.escape(venue_name)}\b", " ", words(residue))
    elif venue_mentioned:
        return "subject"

    # Read-only diet choices require actual explicit lexical evidence. Personal
    # restrictions are routed to policy above; no inferred allergy/diet data.
    normal = words(_READ_INTRO.sub("", residue, count=1))
    def literal_diets(value):
        found = set()
        nonveg = r"\b(?:non veg|nonveg|non vegetarian|nonvegetarian)\b"
        if _has(value, nonveg):
            found.add("nonveg")
            value = re.sub(nonveg, " ", value)
        for diet, pattern in (
            ("veg", r"\b(?:veg|vegetarian)\b"),
            ("eggetarian", r"\beggetarian\b"),
            ("jain", r"\bjain\b"),
        ):
            if _has(value, pattern):
                found.add(diet)
        return found, value

    diets, normal = literal_diets(normal)
    diet_patch = getattr(patches, "diet", None) if patches is not None else None
    if len(diets) > 1 or (diets and plan.diet not in diets):
        return "subject"
    if diet_patch is not None and diet_patch.kind == "set":
        selected_diets, _ = literal_diets(words(diet_patch.evidence.quote))
        if diets != selected_diets or diets != {diet_patch.value.diet}:
            return "subject"
    if diet_patch is not None and diet_patch.kind == "clear" and not re.search(
        r"\b(?:any diet|no diet filter|remove (?:the )?diet filter)\b", text,
    ):
        return "subject"

    prior_topic = (prior.query, prior.cuisine) if prior is not None and act.kind == "refine" else ("", "")
    topic = (plan.query, plan.cuisine)
    remainder = _unknown_residue(normal, explicit_eta=parse_duration(text).maximum is not None)
    if normal.strip() in ("refine", "same options"):
        remainder = []
    if topic == ("", ""):
        if remainder and not explicit_generic(normal):
            return "subject"
        if plan.topic_status == "unresolved":
            return "subject"
    elif topic != prior_topic or remainder:
        if not _grounded_topic(normal, *topic):
            return "subject"
        for name in ("subject", "cuisine"):
            selected = getattr(patches, name, None) if patches is not None else None
            if selected is not None and selected.kind == "set" and not _grounded_topic(
                words(selected.evidence.quote), *topic,
            ):
                return "subject"
    return None


class ReadTurnCommand(StrictModel):
    kind: Literal["read_plan", "clarify", "ack", "decline", "reject"]
    reason: str = Field(min_length=1, max_length=64, pattern=REASON_RE)
    required_field: str | None = Field(
        default=None, min_length=1, max_length=40, pattern=REASON_RE
    )
    browse: BrowseState | None = None
    purpose: Literal["browse", "additional"] = "browse"
    limit: int | None = Field(default=None, ge=0, le=1_000_000)
    available: int | None = Field(default=None, ge=0, le=1_000_000)
    browse_spend: int | None = Field(default=None, ge=0, le=1_000_000)
    quantity: int | None = Field(default=None, ge=1, le=100)
    allow_other_dish: bool = False
    writes_allowed: Literal[False] = False
    origin: OperationOrigin | None = None
    context_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    utterance_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    command_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _read_only_contract(self):
        if self.kind == "read_plan" and self.browse is None:
            raise ValueError("A read plan requires validated browse context.")
        if self.kind in ("clarify", "ack", "decline", "reject") and self.browse is not None:
            raise ValueError("Non-plan commands cannot carry browse authority.")
        if self.kind != "reject":
            if self.origin is None or self.context_digest is None or self.utterance_digest is None:
                raise ValueError("A read command requires admitted resolution proof.")
            if self.command_digest != _digest_json(self.model_dump(mode="json", exclude={"command_digest"})):
                raise ValueError("Read command proof mismatch.")
        return self

    def legacy_browse_task(self):
        checked = validate_internal(ReadTurnCommand, self)
        if checked.kind != "read_plan":
            return None
        return legacy_browse_task(checked.browse)


def _reject(reason: str) -> ReadTurnCommand:
    return ReadTurnCommand(kind="reject", reason=reason)


def _bound_command(resolution: Resolution, **values) -> ReadTurnCommand:
    projected = ReadTurnCommand.model_construct(
        **values, origin=resolution.origin, context_digest=resolution.context_digest,
        utterance_digest=resolution.utterance_digest,
    )
    data = projected.model_dump(mode="json", exclude={"command_digest"})
    data["command_digest"] = _digest_json(data)
    return ReadTurnCommand.model_validate(data)


def prepare_read_turn(resolution, context) -> ReadTurnCommand:
    """Read-only planning from exact resolver output and admitted state.

    A fabricated read/ack/decline is not authority. Recompute the deterministic
    resolution using its ephemeral original utterance, typed proposal and
    exact admitted context; never replay a serialized or detached decision.
    """
    if not isinstance(resolution, (Resolution, dict)) or not isinstance(context, (ImmutableTurnContext, dict)):
        return _reject("invalid_input")
    try:
        resolution = validate_internal(Resolution, resolution)
        context = validate_internal(ImmutableTurnContext, context)
    except Exception:  # noqa: BLE001 - malformed input fails closed
        return _reject("invalid_input")
    if context.pending_issue is not None or isinstance(context.pending, (BudgetQuestionV2, CheckoutFirstV2, CheckoutSecondV2)):
        return _reject("legacy_financial_pending_requires_established_path")
    decision = resolution.decision
    kind = decision.kind
    if kind == "would_mutate":
        return _reject("read_only_activation_rejects_mutation")
    if (
        resolution.origin != context.origin or resolution.context_digest != context.admission_digest
        or resolution.proposal is None or resolution.original_text is None or resolution.utterance_digest is None
    ):
        return _reject("unbound_resolution")
    try:
        canonical = resolve_state(resolution.proposal, context, resolution.original_text)
    except Exception:  # noqa: BLE001 - malformed/corrupted state fails closed
        return _reject("invalid_input")
    if canonical != resolution:
        return _reject("resolution_proof_mismatch")
    if kind == "read_plan":
        if context.browse_issue is not None and resolution.proposal.acts[0].kind == "refine":
            return _reject("invalid_read_context")
        browse = decision.browse
        if browse is None or browse != resolution.proposed_browse:
            return _reject("invalid_input")
        if context.browse_context is not None and context.browse_context.dish_type is not None:
            # The frozen public proposal cannot express the existing positive
            # dish-type requirement. Preserve it on the deterministic route.
            return _bound_command(resolution, kind="clarify", reason="legacy_bridge_unsupported_filter", required_field="diet")
        if decision.reason == "read_history" and not context.memory_enabled:
            return _reject("memory_disabled")
        if not context.memory_enabled and _history_dependent(browse):
            return _reject("memory_disabled")
        if not context.memory_enabled and context.browse_context is not None and _history_dependent(context.browse_context):
            return _reject("memory_disabled")
        if decision.reason == "read_offer_accepted":
            if _semantic_read_issue(resolution, context) is not None:
                return _reject("literal_read_answer_mismatch")
            offer = context.pending
            if not isinstance(offer, ReadOfferV2) or resolution.pending_action != "consume":
                return _reject("read_offer_proof_mismatch")
            if (
                decision.purpose != offer.purpose or decision.quantity != offer.quantity
                or decision.limit != offer.limit or decision.available != offer.available
                or decision.browse_spend != offer.browse_spend or decision.allow_other_dish != offer.allow_other_dish
                or browse.quantity != offer.quantity
            ):
                return _reject("read_offer_proof_mismatch")
            if decision.purpose == "additional":
                # The v2 snapshot contains historical availability, not current
                # authoritative whole-cart total/budget (group members may have
                # changed). Keep additional offers on the established path that
                # re-reads the current cart before searching.
                return _reject("legacy_additional_offer_requires_current_capacity")
            if (
                offer.available is not None or (offer.limit is not None and offer.browse_spend is not None
                    and offer.browse_spend > offer.limit)
                or (offer.browse_spend is not None and browse.spend is not None and offer.browse_spend != browse.spend)
                or (offer.browse_spend is not None and browse.money is not None
                    and (browse.money.scope != "total" or browse.money.maximum != offer.browse_spend))
            ):
                return _reject("read_offer_proof_mismatch")
        elif (
            decision.purpose != "browse" or decision.limit is not None or decision.available is not None
            or decision.browse_spend is not None or decision.allow_other_dish
            or (decision.quantity is not None and decision.quantity != browse.quantity)
        ):
            return _reject("read_offer_proof_mismatch")
        try:
            payload = legacy_browse_task(browse)
            if decision.reason != "read_offer_accepted":
                issue = _literal_read_filter_issue(resolution, context, payload)
                if issue is not None:
                    return _bound_command(resolution, kind="clarify", reason="literal_read_filter_mismatch", required_field=issue)
                issue = _semantic_read_issue(resolution, context)
                if issue is not None:
                    return _bound_command(resolution, kind="clarify", reason="literal_read_semantic_mismatch", required_field=issue)
        except UnsupportedLegacyFilter as exc:
            return _bound_command(resolution, kind="clarify", reason="legacy_bridge_unsupported_filter",
                                  required_field=exc.required_field)
        except (ValueError, TypeError):
            return _reject("invalid_input")
        return _bound_command(
            resolution, kind="read_plan", reason=decision.reason, browse=browse,
            purpose=decision.purpose, limit=decision.limit, available=decision.available,
            browse_spend=decision.browse_spend, quantity=decision.quantity or browse.quantity,
            allow_other_dish=decision.allow_other_dish,
        )
    if kind == "clarify":
        return _bound_command(resolution, kind="clarify", reason=decision.reason, required_field=decision.required_field)
    if kind == "reject":
        return _reject(decision.reason)
    if kind == "ack":
        if _semantic_read_issue(resolution, context) is not None:
            return _reject("literal_read_answer_mismatch")
        command_kind = "decline" if decision.ack_kind == "decline" else "ack"
        return _bound_command(resolution, kind=command_kind, reason=decision.reason)
    return _reject("unsupported_action")
