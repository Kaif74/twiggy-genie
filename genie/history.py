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


_LAST = re.compile(r"\b(?:last (?:time|order|item)|most recent order|what i (?:had|ordered) before)\b")
_EXCLUDE_LAST = re.compile(r"\b(?:not|except|excluding|without)\s+(?:the|my)?\s*last\s+(?:item|order|meal)\b")
_USUAL = re.compile(r"\b(?:usual|usually)\b")
_NEGATED_USUAL = re.compile(
    r"\b(?:don't|do not|never)\s+want\s+(?:my|the)?\s*usual\b"
    r"|\b(?:not|avoid|instead of|anything but|other than)\s+(?:my|the)?\s*usual\b"
)
_FAVORITE = re.compile(r"\b(?:my|our)\s+(?:favou?rite|fav)\b")
_UNTRIED = re.compile(r"\b(?:not tried|haven't tried|have not tried|never tried|never ordered|untried|not ordered before)\b")
_VENUE = re.compile(r"\b(from|at)\s+(?!most\b|least\b|my last\b|the last\b|last time\b)")
_VENUE_STOP = re.compile(
    r"[,.!?;]|\s+(?=(?:under|below|within|over|above|between|not|but|with|without|please|"
    r"and|aur|no|for|excluding|except|budget|today|tomorrow)\b)"
)


def _venue_slots(text):
    positive = None
    excluded = None
    for match in _VENUE.finditer(text):
        tail = text[match.end():]
        is_negative = bool(re.search(r"\b(?:not|except|excluding|avoid)\s*$", text[:match.start()]))
        found = None
        for rid, restaurant in d.REST.items():
            name = restaurant["name"].casefold()
            if re.match(re.escape(name) + r"(?=$|[^\w])", tail) or re.match(
                re.escape(rid.casefold()) + r"(?=$|[^\w])", tail
            ):
                found = rid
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
    # Exact bare venue names in a historical query are also explicit.
    if positive is None and excluded is None:
        matches = [
            rid for rid, restaurant in d.REST.items()
            if re.search(r"(?<!\w)" + re.escape(restaurant["name"].casefold()) + r"(?!\w)", text)
        ]
        if len(matches) == 1:
            positive = matches[0]
        elif len(matches) > 1:
            raise HistoryGroundingError("Which one restaurant should I use for your history?")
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
    for match in re.finditer(r"\b(?:not|except|excluding)\s+(?:the\s+)?", text):
        tail = text[match.end():]
        if re.match(r"(?:from|at|last|my last|spicy|too spicy|dairy|milk|peanuts?|gluten|eggs?|soy|shellfish|tree nuts?)\b", tail):
            continue
        phrase = _VENUE_STOP.split(tail, maxsplit=1)[0].strip()
        canonical = norm(phrase)
        if canonical in known:
            exclusions.add(canonical)
    if len(exclusions) > 1:
        raise HistoryGroundingError("Which exact dish should I exclude from your history?")
    return next(iter(exclusions), None)


def history_query(text):
    """Local bridge to typed BrowseTask.history_mode (not a model interpretation)."""
    s = subject(text)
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


def preference_update(text, existing, cuisines):
    """Return an exact scoped preference update or None for clarification."""
    s = subject(text)
    prefs = dict(existing or {})
    if s in {"disable memory", "forget memory", "forget everything", "forget all preferences", "forget all memory"}:
        return {"enabled": False}
    if s in {"enable memory", "turn on memory"}:
        return {**prefs, "enabled": True}
    if re.fullmatch(r"forget (?:only )?(?:my )?(?:spice|spiciness|spice level)(?: preference)?(?: only)?", s):
        prefs.pop("spice", None)
        return prefs
    if re.fullmatch(r"forget (?:only )?(?:my )?(?:favou?rite )?cuisine(?: preference)?(?: only)?", s):
        prefs.pop("cuisine", None)
        return prefs
    if not s.startswith("remember "):
        return None
    desc = s.removeprefix("remember ").removeprefix("that ")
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
        ):
            return {**prefs, "enabled": True, "cuisine": cuisine}
    return None



def query_from_task(task):
    if not task or task.history_mode is None:
        return None
    return HistoryQuery(task.history_mode, task.restaurant_id, task.excluded_restaurant,
                        task.excluded_dish, task.exclude_last)
