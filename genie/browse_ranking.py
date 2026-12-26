"""User-authored read-only rating and ranking constraints.

Keep these distinct from rupee amounts and cart authority. A missing/ambiguous
rating requests clarification; it must not silently become a generic search.
"""
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

RatingSubject = Literal["dish", "restaurant", "unspecified"]
_NUMBER = r"\d+(?:\.\d+)?"
_MINIMUM_COMPARISON = r"at least|minimum(?: of)?|above|over|greater than|>=|>"
# Recognize unsupported comparator clauses as *rating* spans too. Otherwise
# removing only "4.8 stars" leaves "at most" or "below" for the money parser
# and can discard the user's valid topic/price before saving our question.
_OTHER_COMPARISON = r"not above|not over|at most|maximum(?: of)?|less than|below|under|exactly|equal(?: to)?|around|approximately|about|<=|<"
_COMPARISON = rf"{_MINIMUM_COMPARISON}|{_OTHER_COMPARISON}"
_MINIMUM = re.compile(rf"^(?:{_MINIMUM_COMPARISON})$")
_CUE = re.compile(r"\b(?:ratings?|rated|stars?)\b")
_PREFIX = re.compile(
    rf"\b(?:(?P<subject>dish|restaurant|venue)\s+)?(?:rating|rated|stars?)\s+(?P<comparison>{_COMPARISON})\s*(?P<value>{_NUMBER})(?![\w.])(?:\s+(?:stars?|ratings?))?"
)
_SUFFIX = re.compile(
    rf"(?<!\w)(?P<comparison>{_COMPARISON})\s*(?P<value>{_NUMBER})\s+(?:(?P<subject>dish|restaurant|venue)\s+)?(?:ratings?|stars?)\b"
)
_RESTAURANT_CONTEXT = re.compile(r"\b(?:restaurants?|venues?)\s+(?:with\s+|rated\s+)?$")
_UNQUALIFIED = re.compile(
    rf"\b(?:(?:dish|restaurant|venue)\s+)?(?:rating|rated|stars?)\s+{_NUMBER}(?![\w.])"
    rf"|(?<![\w.]){_NUMBER}\s+(?:(?:dish|restaurant|venue)\s+)?(?:ratings?|stars?)\b"
)
_NOT_CHEAPEST = re.compile(r"\b(?:not|except|excluding|skip)\s+(?:the\s+)?(?:cheapest|lowest[- ]priced)(?:\s+(?:one|option|item|dish))?\b")
_INCLUDE_CHEAPEST = re.compile(r"\b(?:include|show)\s+(?:the\s+)?cheapest(?:\s+(?:one|option|item|dish))?\s+(?:too|as well|again)\b")


@dataclass(frozen=True)
class RatingPatch:
    residue: str
    mentioned: bool = False
    subject: RatingSubject = "dish"
    minimum: float | None = None
    error: str = ""


def rating_question(subject):
    if subject == "unspecified":
        return "Do you mean the dish rating or restaurant rating? I’ll keep your other search filters."
    return f"What minimum {subject} rating should I use, from 0 to 5? I’ll keep your other search filters."


def _strip_spans(text, spans):
    for start, end in sorted(spans, reverse=True):
        text = text[:start] + " " + text[end:]
    return " ".join(text.split())


def _subject(text, start, subject=None, fallback=None):
    if subject in ("restaurant", "venue") or _RESTAURANT_CONTEXT.search(text[:start]):
        return "restaurant"
    if subject == "dish":
        return "dish"
    return fallback or "dish"


def rating_patch(text, pending: RatingSubject | None = None, prior: RatingSubject | None = None):
    """Parse minimum stars/rating before money; do not silently reinterpret a number.

    A bare number is an answer only to a preceding explicit minimum-rating
    question. Keep all other unsupported phrases as a typed pending question.
    """
    if pending and (answer := re.fullmatch(rf"(?:(?P<comparison>{_COMPARISON})\s*)?(?P<value>{_NUMBER})", text.strip())):
        comparison = answer["comparison"]
        value = float(answer["value"])
        # A non-rating-sized lower/upper comparator (e.g. "Under ₹160"
        # or "Under 160") remains a price refinement, even while the
        # rating question is unresolved. A bare valid rating-sized answer
        # instead belongs to the existing question.
        if comparison is None or _MINIMUM.fullmatch(comparison) or value <= 5:
            if pending == "unspecified":
                return RatingPatch("", True, pending, error=rating_question(pending))
            if comparison is not None and not _MINIMUM.fullmatch(comparison):
                return RatingPatch("", True, pending, error=rating_question(pending))
            if 0 <= value <= 5:
                if comparison in ("above", "over", "greater than", ">"):
                    value = math.nextafter(value, math.inf)
                if value <= 5:
                    return RatingPatch("", True, pending, value)
            return RatingPatch("", True, pending, error=f"Choose a {pending} rating between 0 and 5.")
    if not _CUE.search(text):
        return RatingPatch(text)
    found = []
    for pattern in (_PREFIX, _SUFFIX):
        for match in pattern.finditer(text):
            if any(match.start() < old.end() and match.end() > old.start() for old in found):
                continue
            found.append(match)
    if not found:
        subject = "restaurant" if re.search(r"\b(?:restaurant|venue)s?\s+(?:with\s+)?(?:rating|stars?|rated)\b", text) else (pending or prior or "dish")
        residue = _strip_spans(text, [m.span() for m in _UNQUALIFIED.finditer(text)])
        return RatingPatch(residue, True, subject, error=rating_question(subject))
    spans = [m.span() for m in found]
    match = found[0]
    # A generic "from restaurants with/rated..." is the rating scope,
    # not an unresolved restaurant named "restaurants".
    generic_venue = re.search(r"\b(?:from|at)\s+(?:restaurants?|venues?)\s+(?:with\s+)?$", text[:match.start()])
    if generic_venue:
        spans[0] = (generic_venue.start(), match.end())
    residue = _strip_spans(text, spans)
    # A filter-only reply to the current rating question retains its subject.
    # A new explicit dish/venue topic with bare stars defaults to dish rating.
    filter_only = not residue.strip(" ,.!?") or bool(re.fullmatch(r"(?:please|what about|how about|and|with)", residue.strip(" ,.!?")))
    subject = _subject(text, match.start(), match["subject"], (pending or prior) if filter_only else None)
    if subject == "unspecified":
        return RatingPatch(residue, True, subject, error=rating_question(subject))
    if len(found) != 1 or _CUE.search(residue):
        return RatingPatch(residue, True, subject, error=f"Please specify one minimum {subject} rating at a time. I’ll keep your other search filters.")
    if not _MINIMUM.fullmatch(match["comparison"]):
        # Acknowledge that this is an authored rating constraint, but do
        # not treat an unsupported maximum/exact/approximate rating as a
        # minimum or drop it while returning unqualified results.
        return RatingPatch(residue, True, subject, error=rating_question(subject))
    value = float(match["value"])
    if not 0 <= value <= 5:
        return RatingPatch(residue, True, subject, error=f"Choose a {subject} rating between 0 and 5.")
    if match["comparison"] in ("above", "over", "greater than", ">"):
        value = math.nextafter(value, math.inf)
        if value > 5:
            return RatingPatch(residue, True, subject, error=f"No {subject} rating is above 5. Which minimum should I use?")
    return RatingPatch(residue, True, subject, value)


def cheapest_patch(text):
    """An exact negation of the lowest price is a read filter, not a write."""
    exclude = bool(_NOT_CHEAPEST.search(text))
    include = bool(_INCLUDE_CHEAPEST.search(text))
    if exclude and include:
        return None, "Should I exclude the lowest-priced options or include them?"
    return (True if exclude else False if include else None), ""

def cheapest_topic_residue(text):
    """Remove exactly supported cheapest-choice spans from read subject only."""
    return _strip_spans(text, [
        match.span()
        for pattern in (_NOT_CHEAPEST, _INCLUDE_CHEAPEST)
        for match in pattern.finditer(text)
    ])


def _surface(text):
    return " ".join(re.findall(r"[\w\u0900-\u097f]+", unicodedata.normalize("NFKC", text).casefold().replace("’", "'")))


def excluded_dish(dish, target):
    if not target:
        return False
    return target.casefold() == dish["id"].casefold() or all(
        token in _surface(dish["name"]) for token in _surface(target).split()
    )


def cheapest_matches(restaurants, dishes, *, allowed=None, excluded=None):
    """Find the actual minimum from a *complete* authoritative match set.

    Search returns all matching dish IDs per eligible restaurant, after
    current price/quantity/diet/ETA/cart filters. Drop an explicitly excluded
    dish and any history allowlist before computing the minimum. This helper
    does not query a second cart or infer prices from model output.
    """
    matches = []
    for restaurant in restaurants:
        rows = [dishes[did] for did in restaurant.get("matching_dish_ids", [])
                if did in dishes and (allowed is None or did in allowed)
                and not excluded_dish(dishes[did], excluded)]
        matches.append((restaurant, rows))
    floor = min((dish["price"] for _, rows in matches for dish in rows), default=None)
    if floor is None:
        return None, []
    return floor, [restaurant for restaurant, rows in matches if any(dish["price"] > floor for dish in rows)]


def remove_cheapest(rows):
    floor = min((row["price"] for row in rows), default=None)
    return floor, [row for row in rows if floor is not None and row["price"] > floor]
