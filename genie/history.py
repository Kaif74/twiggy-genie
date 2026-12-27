"""Owned, bounded delivered-history facts and explicit preference edits.

No provider call, history mutation, cross-account lookup, or inferred purchase
authority belongs here. The current catalogue/policy and commerce gates
remain responsible for validating every recommendation and cart edit.
"""
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

from sqlalchemy import func, select

from . import db as d
from .cart_actions import norm, subject
from .commerce import STAGES

HISTORY_DAYS = 90
HISTORY_ORDERS = 200
HISTORY_WINDOW = f"the latest {HISTORY_ORDERS} delivered orders within {HISTORY_DAYS} days"
HistoryMode = Literal["usual", "last", "untried", "favorite"]


@dataclass(frozen=True)
class HistoryQuery:
    mode: HistoryMode
    restaurant_id: str | None = None
    excluded_restaurant: str | None = None
    excluded_dish: str | None = None
    exclude_last: bool = False

    def dump(self):
        return vars(self).copy()

    @classmethod
    def load(cls, value):
        if not isinstance(value, dict):
            return None
        mode = value.get("mode")
        if not isinstance(mode, str) or mode not in {"usual", "last", "untried", "favorite"}:
            return None
        restaurant = value.get("restaurant_id")
        excluded = value.get("excluded_restaurant")
        dish = value.get("excluded_dish")
        if (
            restaurant is not None and (not isinstance(restaurant, str) or restaurant not in d.REST)
            or excluded is not None and (not isinstance(excluded, str) or excluded not in d.REST)
        ):
            return None
        if dish is not None and (not isinstance(dish, str) or len(dish) > 90):
            return None
        return cls(mode, restaurant, excluded, dish, value.get("exclude_last") is True)


class HistoryGroundingError(ValueError):
    pass


@dataclass(frozen=True)
class HistoryLine:
    dish_id: str
    quantity: int | None


@dataclass(frozen=True)
class HistoryOrder:
    created: float
    lines: tuple[HistoryLine, ...]
    complete: bool
    restaurant_id: str | None = None

    @property
    def dish_ids(self):
        return frozenset(line.dish_id for line in self.lines)

    @property
    def quantities(self):
        counts = Counter()
        for line in self.lines:
            if line.quantity is not None:
                counts[line.dish_id] += line.quantity
        return dict(counts)


@dataclass(frozen=True)
class HistoryIndex:
    enabled: bool
    preferences: dict = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    last_ordered: dict[str, float] = field(default_factory=dict)
    latest: HistoryOrder | None = None
    truncated: bool = False
    orders: tuple[HistoryOrder, ...] = ()

    @property
    def tried(self):
        return frozenset(self.counts)

    def rank_key(self, dish_id):
        # One delivered order containing a dish is one vote, regardless of
        # quantity. Ties use recency of ordering, then stable catalogue ID.
        return (-self.counts.get(dish_id, 0), -self.last_ordered.get(dish_id, 0), dish_id)

    def latest_for(self, query):
        if not query or not (query.restaurant_id or query.excluded_restaurant):
            return self.latest
        return next((
            order for order in self.orders
            if (not query.restaurant_id or order.restaurant_id == query.restaurant_id)
            and (not query.excluded_restaurant or order.restaurant_id != query.excluded_restaurant)
        ), None)

    def candidates(self, query):
        if query.mode == "untried":
            pool = d.DISH.keys()
        elif query.mode == "last":
            latest = self.latest_for(query)
            pool = latest.dish_ids if latest else ()
        else:
            pool = self.counts.keys()
        return frozenset(did for did in pool if self.permits(did, query))

    def permits(self, dish_id, query):
        latest = self.latest_for(query) if query.mode == "last" or query.exclude_last else None
        if query.mode == "untried":
            if dish_id in self.counts:
                return False
        elif query.mode == "last":
            if not latest or dish_id not in latest.quantities:
                return False
        elif dish_id not in self.counts:
            return False
        dish = d.DISH.get(dish_id)
        if not dish:
            return False
        if query.restaurant_id and dish["restaurant_id"] != query.restaurant_id:
            return False
        if query.excluded_restaurant and dish["restaurant_id"] == query.excluded_restaurant:
            return False
        if query.excluded_dish and (
            norm(query.excluded_dish) == norm(dish_id)
            or f" {norm(query.excluded_dish)} " in f" {norm(dish['name'])} "
        ):
            return False
        return not (query.exclude_last and latest and dish_id in latest.dish_ids)


def _personal_lines(snapshot):
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("items"), list):
        return (), False
    own = []
    complete = True
    for item in snapshot["items"]:
        if not isinstance(item, dict) or item.get("mine") is not True or item.get("shared") is not False:
            continue
        did, qty = item.get("dish_id"), item.get("quantity")
        if not isinstance(did, str) or not re.fullmatch(r"D\d{4}", did):
            complete = False
            continue
        # Older sparse snapshots can establish an owned dish membership but
        # not its exact quantity. Count the delivered order as one occurrence;
        # never make up a quantity for an exact replay.
        if "quantity" not in item:
            own.append(HistoryLine(did, None))
            complete = False
            continue
        if type(qty) is not int or not 1 <= qty <= 100:
            complete = False
            continue
        # Retain the historical identity even if the dish has since left the
        # catalogue. Exact reorder must never silently substitute another SKU.
        own.append(HistoryLine(did, qty))
    return tuple(own), complete


def load_owned_history(db, actor_id, *, now=None):
    """Read only an authenticated actor's bounded delivered personal history.

    SQL applies the simulator's exact delivery threshold before LIMIT: recent
    cancelled or still-active rows cannot hide older delivered orders.
    Missing/disabled personalization returns without selecting order rows.
    """
    preferences = db.scalar(select(d.User.preferences).where(d.User.id == actor_id))
    if preferences is None:
        return HistoryIndex(False)
    preferences = dict(preferences)
    if preferences.get("enabled", True) is not True:
        return HistoryIndex(False, {"enabled": False})
    current = d.now() if now is None else now
    delivered_seconds = next(t for t, label in STAGES if label == "DELIVERED")
    delivered_at = d.Order.created + delivered_seconds / func.nullif(d.Order.speed, 0)
    rows = db.execute(
        select(d.Order.created, d.Order.snapshot)
        .where(
            d.Order.owner == actor_id, d.Order.cancelled.is_(None),
            d.Order.speed > 0, delivered_at <= current,
            d.Order.created >= current - HISTORY_DAYS * 86400,
        )
        .order_by(d.Order.created.desc(), d.Order.id.asc())
        .limit(HISTORY_ORDERS + 1)
    ).all()
    counts = Counter()
    latest_by_dish = {}
    orders = []
    for created, snapshot in rows[:HISTORY_ORDERS]:
        lines, complete = _personal_lines(snapshot)
        if not lines and complete:
            continue
        # Resolve the stored venue identity exactly, not from descriptive
        # text or a guessed restaurant. Current dish IDs can establish the
        # venue when an old snapshot omitted its canonical display name.
        restaurant_name = snapshot.get("restaurant") if isinstance(snapshot, dict) else None
        rid = next((
            key for key, r in d.REST.items()
            if isinstance(restaurant_name, str) and r["name"].casefold() == restaurant_name.casefold()
        ), None)
        ids = {d.DISH[line.dish_id]["restaurant_id"] for line in lines if line.dish_id in d.DISH}
        if len(ids) == 1 and rid is None:
            rid = next(iter(ids))
        if rid and ids and ids != {rid}:
            complete = False
        orders.append(HistoryOrder(created, lines, complete, rid))
        for did in {line.dish_id for line in lines}:
            counts[did] += 1
            latest_by_dish.setdefault(did, created)
    return HistoryIndex(
        True, preferences, dict(counts), latest_by_dish, orders[0] if orders else None,
        len(rows) > HISTORY_ORDERS, tuple(orders),
    )


_LAST = re.compile(
    r"\b(?:last (?:time|order|item)|most recent order|what i (?:had|ordered) before)\b"
    r"|\b(?:pichl[iae]|pichhl[iae]|pichle)\s+(?:order|baar|bar)(?=$|[\s,.;!?])"
    r"|(?:पिछला|पिछले)\s+(?:ऑर्डर|आर्डर)|पिछली\s+बार"
)
_EXCLUDE_LAST = re.compile(r"\b(?:not|except|excluding|without)\s+(?:the|my)?\s*last\s+(?:item|order|meal)\b")
_USUAL = re.compile(
    r"\b(?:usual|usually)\b|\b(?:my|our|mera|meri)\s+(?:go[- ]to|regular)\s+(?:order|dish|meal)\b"
)
_NEGATED_USUAL = re.compile(
    r"\b(?:don't|do not|never)\s+want\s+(?:my|the)?\s*usual\b"
    r"|\b(?:not|avoid|instead of|anything but|other than)\s+(?:my|the)?\s*usual\b"
)
# A refusal to display prior history is not a request to display it, and
# unlike "anything but my usual" it need not request another dish at all.
_HISTORY_DISPLAY_DECLINE = re.compile(
    r"\b(?:don't|do not|never)\s+(?:"
    r"show|display|tell|recommend|suggest|list|retrieve|bring up"
    r"|want to (?:see|view|hear|look at))\s+(?:me\s+)?"
    r"(?:my|our|the)\s+(?:usual|favou?rites?|fav|last order|go[- ]to order|regular order)\b"
    r"|\b(?:mera|meri|mere|my)\s+(?:usual|favou?rite|fav)\s+"
    r"(?:mat|nahi|nahin)\s+(?:dikhana|dikhao|dikhaiye|batana|batao|recommend karna|suggest karna)\b"
    r"|(?:मेरा|मेरी|मेरे)\s+(?:पसंदीदा(?: खाना| डिश)?|पिछला ऑर्डर)\s+(?:मत|नहीं)"
    r"\s+(?:दिखाना|दिखाओ|दिखाइए|बताना|बताओ)"
)
_FAVORITE = re.compile(
    r"\b(?:my|our|mera|meri|mere)\s+(?:favou?rites?|fav)\b"
    r"|\b(?:what do i order|what (?:i've|i have) ordered)\s+most often\b"
    r"|\b(?:main|mai|mein)\s+aksar\s+(?:kya\s+)?(?:order|mangat[aei])"
    r"(?:\s+kart[aei]\s+h(?:oon|un|u))?\b"
    r"|(?:मेरा|मेरी|मेरे)\s+पसंदीदा(?=$|[\s,.;!?])"
    r"|मैं\s+अक्सर\s+क्या\s+(?:मंगाता|मंगाती|मँगाता|मँगाती|ऑर्डर करता|ऑर्डर करती)"
)
_UNTRIED = re.compile(
    r"\b(?:not tried|haven't tried|have not tried|never tried|never ordered|untried|not ordered before)\b"
    r"|\b(?:pehle|pahle)\s+(?:(?:order|try)\s+(?:nahi|nahin)\s+(?:kiya|kia)|"
    r"(?:nahi|nahin)\s+(?:khaya|try kiya|order kiya))\b"
    r"|पहले\s+(?:ऑर्डर\s+नहीं\s+किया|नहीं\s+खाया)"
)
# Couple display polarity to the same positive history recognizers.
# This keeps new aliases (favourite dish, last order, frequent past
# purchases, and previously untried dishes) from weakening opt-out.
_DISPLAY_PREFIX = re.compile(
    r"\b(?:don't|do not|never|not|avoid)\s+(?:(?:want you to|want to)\s+)?"
    r"(?:show(?:ing)?|display(?:ing)?|tell(?:ing)?|recommend(?:ing)?|"
    r"suggest(?:ing)?|list(?:ing)?|retrieve|bring up|see|view|hear|look at)\b"
)
_DISPLAY_HI_VERB = (
    r"(?:dikhana|dikhao|dikhaiye|batana|batao|batayiye|show|"
    r"recommend karna|suggest karna|recommend karo|suggest karo|chahiye|"
    r"दिखाना|दिखाओ|दिखाइए|बताना|बताओ|बताइए|चाहिए)"
)
_DISPLAY_HI_NEG = r"(?:mat|nahi|nahin|nhi|नहीं|नही|मत)"
_DISPLAY_SUFFIX = re.compile(
    rf"(?<![\w\u0900-\u097f])(?:{_DISPLAY_HI_NEG}\s+{_DISPLAY_HI_VERB}"
    rf"|{_DISPLAY_HI_VERB}\s+{_DISPLAY_HI_NEG})(?=$|[\s,.;!?।])"
)
_ANAPHORIC_DISPLAY_DECLINE = re.compile(
    r"(?:(?:please|now)\s+)?(?:don't|do not|never|not)\s+"
    r"(?:show|display|tell|recommend|suggest|list)\s*(?:me\s+)?(?:it|that|them|those)?"
    r"(?:\s+please)?"
    rf"|(?:(?:please|ab)\s+)?(?:isko|ise|इसे|इसको)?\s*"
    rf"(?:{_DISPLAY_HI_NEG}\s+{_DISPLAY_HI_VERB}|{_DISPLAY_HI_VERB}\s+{_DISPLAY_HI_NEG})"
    r"(?:\s+please)?"
)


def _refuses_history_display(text):
    if _HISTORY_DISPLAY_DECLINE.search(text):
        return True
    # Scope to a clause: rejecting a dish/venue is not rejecting the
    # historical subject itself. Never turn one-time refusal into a saved
    # preference edit.
    prior_reference = False
    for clause in re.split(r"[,;.!?।]+|\b(?:but|however|lekin|magar)\b", text):
        clause = clause.strip()
        if prior_reference and _ANAPHORIC_DISPLAY_DECLINE.fullmatch(clause):
            return True
        references = [
            match for selector in (_USUAL, _FAVORITE, _LAST, _UNTRIED)
            for match in selector.finditer(clause)
        ]
        prefix = _DISPLAY_PREFIX.search(clause)
        suffix = _DISPLAY_SUFFIX.search(clause)
        if any(
            (prefix and prefix.end() <= reference.start())
            or (suffix and reference.end() <= suffix.start())
            for reference in references
        ):
            return True
        prior_reference = bool(references)
    return False


_VENUE = re.compile(r"\b(from|at)\s+(?!most\b|least\b|my last\b|the last\b|last time\b)")
_VENUE_STOP = re.compile(
    r"[,.!?;]|\s+(?=(?:under|below|within|over|above|between|not|but|with|without|please|"
    r"and|aur|no|for|excluding|except|budget|today|tomorrow)\b)"
)


# Suffix negation is a grammatical role, not a restaurant identity.
# Avoid matching distant "nahi" after a different qualifier.
_SUFFIX_VENUE_DECLINE = re.compile(
    r"^\s*(?:(?:se|से)\s+)?(?:nahi|nahin|mat|नहीं|नही|मत)(?=$|[\s,.;!?])"
)


def venue_is_excluded(text, start, end):
    """Exact venue occurrence negated by a prefix or immediate Hindi suffix."""
    return bool(re.search(
        r"\b(?:not|except|excluding|avoid)\s+(?:(?:from|at)\s+)?$", text[:start]
    ) or _SUFFIX_VENUE_DECLINE.match(text[end:]))


def _venue_slots(text):
    positive = None
    excluded = None
    for match in _VENUE.finditer(text):
        tail = text[match.end():]
        found = None
        is_negative = False
        for rid, restaurant in d.REST.items():
            name = restaurant["name"].casefold()
            exact_venue = re.match(
                r"(?:" + re.escape(name) + "|" + re.escape(rid.casefold()) + r")(?=$|[^\w])",
                tail,
            )
            if exact_venue:
                found = rid
                is_negative = venue_is_excluded(text, match.end(), match.end() + exact_venue.end())
                break
        if not found:
            unknown = _VENUE_STOP.split(tail, maxsplit=1)[0].strip()[:80]
            raise HistoryGroundingError(f"I couldn't find the restaurant {unknown or 'you named'}. Please check its exact name.")
        if is_negative:
            if excluded is not None and excluded != found:
                raise HistoryGroundingError("Which restaurant should I exclude?")
            excluded = found
        elif positive is not None and positive != found:
            raise HistoryGroundingError("Which one restaurant should I use for your history?")
        else:
            positive = found
    # Bare exact venues are explicit even alongside a from/at occurrence.
    # Do not silently discard a second excluded venue or reverse its polarity.
    for rid, restaurant in d.REST.items():
        for match in re.finditer(
            r"(?<!\w)(?:" + re.escape(restaurant["name"].casefold())
            + "|" + re.escape(rid.casefold()) + r")(?!\w)", text,
        ):
            if venue_is_excluded(text, *match.span()):
                if excluded is not None and excluded != rid:
                    raise HistoryGroundingError("Which restaurant should I exclude?")
                excluded = rid
            else:
                if positive is not None and positive != rid:
                    raise HistoryGroundingError("Which one restaurant should I use for your history?")
                positive = rid
    if positive and positive == excluded:
        raise HistoryGroundingError("The requested and excluded restaurant are the same. Which should I use?")
    return positive, excluded


def _dish_exclusion(text):
    """Narrow history-only exclusion; 4A supplies the general typed slot."""
    known = {norm(did) for did in d.DISH}
    known.update(norm(dish["name"]) for dish in d.DISH.values())
    known.update(norm(dish["name"].split("(")[0]) for dish in d.DISH.values())
    known.update({"dosa", "idli", "biryani", "paneer", "paratha", "chicken", "salad"})
    exclusions = set()
    for match in re.finditer(
        r"\b(?:(?:not|except|excluding)|(?:don't|do not|never)\s+"
        r"(?:(?:want to\s+)?(?:show|see|recommend|suggest|list)|want))\s+(?:me\s+)?(?:the\s+)?", text,
    ):
        tail = text[match.end():]
        if re.match(r"(?:from|at|last|my last|spicy|too spicy|dairy|milk|peanuts?|gluten|eggs?|soy|shellfish|tree nuts?)\b", tail):
            continue
        phrase = _VENUE_STOP.split(tail, maxsplit=1)[0].strip()
        canonical = norm(phrase)
        if canonical in known:
            exclusions.add(canonical)
    # Hindi commonly puts negation after the exact object, sometimes with
    # no following verb ("Gulab Jamun nahi"). Restrict to the immediate
    # known dish ending at the negation, not every earlier dish mention.
    venue_names = {norm(rid) for rid in d.REST}
    venue_names.update(norm(r["name"]) for r in d.REST.values())
    for clause in re.split(r"[,;.!?]+|\b(?:but|however|lekin|magar)\b", text):
        denied = re.search(
            r"\s+(?:nahi|nahin|mat|नहीं|नही|मत)"
            r"(?=\s*(?:chahiye|chaahiye|karo|karna|चाहिए|करो|करना)?\s*$)",
            clause,
        )
        if not denied:
            continue
        target = norm(clause[:denied.start()])
        # An exact restaurant name ending just before "se nahi" is not
        # a dish. The venue resolver already owns that exclusion.
        without_se = re.sub(r"\s+(?:se|से)$", "", target)
        if any(without_se == v or without_se.endswith(" " + v) for v in venue_names):
            continue
        candidates = [v for v in known if target == v or target.endswith(" " + v)]
        if candidates:
            exclusions.add(max(candidates, key=lambda v: (len(v), v)))
    if len(exclusions) > 1:
        raise HistoryGroundingError("Which exact dish should I exclude from your history?")
    return next(iter(exclusions), None)


def history_query(text):
    """Local bridge to typed BrowseTask.history_mode (not a model interpretation)."""
    s = subject(text)
    if _refuses_history_display(s):
        raise HistoryGroundingError("I won't show that order history. What else would you like?")
    exclude_last = bool(_EXCLUDE_LAST.search(s))
    if _NEGATED_USUAL.search(s):
        mode = "untried"
    elif _UNTRIED.search(s) and (_USUAL.search(s) or _FAVORITE.search(s)):
        raise HistoryGroundingError("Would you like a previous favourite or a dish not in your recent history?")
    elif _UNTRIED.search(s):
        mode = "untried"
    elif _USUAL.search(s):
        mode = "usual"
    elif _FAVORITE.search(s):
        mode = "favorite"
    elif _LAST.search(s) and not exclude_last:
        mode = "last"
    else:
        return None
    restaurant, excluded = _venue_slots(s)
    return HistoryQuery(mode, restaurant, excluded, _dish_exclusion(s), exclude_last=exclude_last)


def explicit_last_reorder(text):
    # A bare reference, browse prompt or hypothetical is never an add.
    return bool(re.fullmatch(
        r"(?:(?:please|now)\s+)?(?:reorder|repeat|order)\s+"
        r"(?:my last order|the same as last time|same as last time|my last meal)(?: please)?",
        subject(text),
    ))


# Explicit privacy commands only; don't turn descriptions/questions about
# memory into writes or delete order records. The new aliases opt out while
# preserving unrelated saved preference fields, for a future explicit opt-in.
_PERSONAL_HISTORY = r"(?:my\s+(?:(?:order|purchase) history|(?:previous|past) orders))"
_MEMORY_TARGET = r"(?:(?:my\s+)?(?:preference\s+)?memory)"
_REQUEST_COURTESY = r"(?:please\s+)?(?:(?:can|could|would|will) you\s+(?:please\s+)?)?"
_MEMORY_OPTOUT_ALIAS = re.compile(
    _REQUEST_COURTESY
    + rf"(?:"
    rf"(?:turn off|switch off|disable|stop using)\s+{_MEMORY_TARGET}"
    rf"|(?:turn|switch)\s+{_MEMORY_TARGET}\s+off"
    rf"|(?:stop using|forget)\s+{_PERSONAL_HISTORY}"
    rf"|(?:don't|do not|never)\s+(?:use|remember)\s+(?:{_PERSONAL_HISTORY}|{_MEMORY_TARGET})"
    rf"|i\s+(?:don't|do not)\s+want you to use\s+(?:{_PERSONAL_HISTORY}|{_MEMORY_TARGET})"
    r"|(?:meri\s+|mera\s+)?memory\s+(?:band|off)\s+(?:karo|kar do|kijiye)"
    r"|(?:मेरी\s+)?मेमोरी\s+बंद\s+(?:करो|कर दो|कीजिए))"
    r"(?:\s+please)?"
)


_REMEMBER_COMMAND = re.compile(
    r"^(?:please\s+)?(?:remember|yaad rakhna|yaad rakho|याद रखना|याद रखो)\s+"
)
_FORGET_SPICE_ALIAS = re.compile(
    r"(?:please\s+)?(?:meri|mera|my)\s+(?:spicy|spice|spiciness)\s+preference\s+"
    r"(?:bhool jao|bhul jao|bhool jana)(?:\s+please)?"
    r"|(?:मेरी|मेरा)\s+(?:स्पाइस|तीखेपन की)\s+(?:पसंद|प्रेफरेंस)\s+भूल\s+जाओ"
)
_FORGET_CUISINE_ALIAS = re.compile(
    r"(?:please\s+)?(?:meri|mera|my)\s+(?:favou?rite\s+)?cuisine\s+preference\s+"
    r"(?:bhool jao|bhul jao|bhool jana)(?:\s+please)?"
)


def preference_command(text):
    """Recognise an explicit preference instruction, not a food search."""
    s = subject(text)
    return bool(
        _MEMORY_OPTOUT_ALIAS.fullmatch(s)
        or _REMEMBER_COMMAND.match(s)
        or _FORGET_SPICE_ALIAS.fullmatch(s)
        or _FORGET_CUISINE_ALIAS.fullmatch(s)
        or s.startswith(("forget ", "disable memory", "enable memory", "turn on memory"))
    )


def preference_update(text, existing, cuisines):
    """Return an exact scoped preference update or None for clarification."""
    s = subject(text)
    prefs = dict(existing or {})
    if s in {"disable memory", "forget memory", "forget everything", "forget all preferences", "forget all memory"}:
        return {"enabled": False}
    if _MEMORY_OPTOUT_ALIAS.fullmatch(s):
        return {**prefs, "enabled": False}
    if s in {"enable memory", "turn on memory"}:
        return {**prefs, "enabled": True}
    if re.fullmatch(r"forget (?:only )?(?:my )?(?:spice|spiciness|spice level)(?: preference)?(?: only)?", s):
        prefs.pop("spice", None)
        return prefs
    if re.fullmatch(r"forget (?:only )?(?:my )?(?:favou?rite )?cuisine(?: preference)?(?: only)?", s):
        prefs.pop("cuisine", None)
        return prefs
    if _FORGET_SPICE_ALIAS.fullmatch(s):
        prefs.pop("spice", None)
        return prefs
    if _FORGET_CUISINE_ALIAS.fullmatch(s):
        prefs.pop("cuisine", None)
        return prefs
    command = _REMEMBER_COMMAND.match(s)
    if not command:
        return None
    desc = s[command.end():].removeprefix("that ")
    if re.fullmatch(
        r"(?:mujhe\s+)?(?:spicy|teekha|tikha)(?: food)?\s+pasand\s+(?:nahi|nahin)(?: hai)?"
        r"|मुझे\s+(?:तीखा|स्पाइसी)(?: खाना)?\s+पसंद\s+नहीं(?: है)?",
        desc,
    ):
        return {**prefs, "enabled": True, "spice": "mild"}
    if re.fullmatch(
        r"(?:mujhe\s+)?(?:spicy|teekha|tikha)(?: food)?\s+pasand(?: hai)?"
        r"|मुझे\s+(?:तीखा|स्पाइसी)(?: खाना)?\s+पसंद(?: है)?",
        desc,
    ):
        return {**prefs, "enabled": True, "spice": "spicy"}
    if re.fullmatch(r"(?:i (?:don't|do not) like|i dislike|i prefer not)\s+(?:very )?spicy(?: food)?", desc):
        return {**prefs, "enabled": True, "spice": "mild"}
    if re.fullmatch(r"(?:(?:i like|i prefer|my preference is)\s+)?(?:mild|nonspicy|not spicy)(?: food)?", desc):
        return {**prefs, "enabled": True, "spice": "mild"}
    if re.fullmatch(r"(?:(?:i like|i prefer|my preference is)\s+)?spicy(?: food)?", desc):
        return {**prefs, "enabled": True, "spice": "spicy"}
    for cuisine in sorted(set(cuisines)):
        if re.fullmatch(
            r"(?:(?:i like|i prefer|my favou?rite cuisine is)\s+)?"
            + re.escape(cuisine.casefold()) + r"(?: food)?", desc,
        ) or re.fullmatch(
            r"(?:mujhe\s+)" + re.escape(cuisine.casefold())
            + r"(?: food)?\s+pasand(?: hai)?", desc,
        ):
            return {**prefs, "enabled": True, "cuisine": cuisine}
    return None



def query_from_task(task):
    if not task or task.history_mode is None:
        return None
    return HistoryQuery(task.history_mode, task.restaurant_id, task.excluded_restaurant,
                        task.excluded_dish, task.exclude_last)
