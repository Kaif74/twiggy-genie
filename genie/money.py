"""Deterministic INR range parsing. Model guesses cannot authorize spending.

Catalogue prices are integer rupees. Store inclusive integer bounds after
mathematically applying strict/inclusive decimal comparisons; conversion to
per-unit prices always happens before catalogue ranking.
"""

import re
import unicodedata
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation
from itertools import pairwise
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .duration import parse_duration

MoneyScope = Literal["total", "unit", "remaining"]
MAX_RUPEES = 1_000_000


class MoneyRange(BaseModel):
    minimum: int | None = Field(None, ge=0, le=MAX_RUPEES, strict=True)
    maximum: int | None = Field(None, ge=0, le=MAX_RUPEES, strict=True)
    scope: MoneyScope = "total"

    @model_validator(mode="after")
    def ordered(self):
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("The minimum exceeds the maximum.")
        return self

    def unit_bounds(self, quantity: int, *, available: int | None = None):
        """Map effective total/unit bounds to exact integer per-unit bounds."""
        if type(quantity) is not int or not 1 <= quantity <= 100:
            raise ValueError("Choose 1 to 100 items.")
        lo, hi = self.minimum, self.maximum
        if self.scope == "remaining":
            if available is None:
                raise ValueError("Check the remaining cart budget first.")
            available = max(0, available)
            hi = available if hi is None else min(hi, available)
        if self.scope != "unit":
            lo = (lo + quantity - 1) // quantity if lo is not None else None
            hi = hi // quantity if hi is not None else None
        return lo, hi


@dataclass(frozen=True)
class MoneyParse:
    money: MoneyRange | None = None
    error: str | None = None
    explicit_min: bool = False
    explicit_max: bool = False
    explicit_scope: bool = False
    explicit_comparator: bool = False
    residue: str = ""
    money_only: bool = False


# A signed amount is recognized and then rejected as invalid, not silently
# stripped to a positive prefix. Comma grouping and decimal units are verified
# in _amount(), rather than accepting a valid-looking initial digit sequence.
_NUM = r"[+-]?\d(?:[\d,]*\d)?(?:\.\d+)?"
_CUR = r"(?:₹|rs\.?|inr)"
_UNIT = r"(?:rupees?|rs\.?|inr|paise|paisa|lakhs?|lacs?|crores?|thousand|k)"
_AMT = rf"(?:{_CUR}\s*)?{_NUM}(?:\s*{_UNIT}\b)?"
_END = r"(?!\w|,\d|\.\d|[/⁄:]\s*\d)"
_AMOUNT_RE = re.compile(
    rf"(?P<cur>{_CUR}\s*)?(?P<num>{_NUM})(?:\s*(?P<unit>{_UNIT}))?$"
)
_CURRENCY_RE = re.compile(
    r"₹|\b(?:inr|rs\.?|rupees?|paise|paisa|lakhs?|lacs?|crores?)\b"
)
_FOREIGN_RE = re.compile(r"[$€£¥]|\b(?:usd|eur|gbp|aed|qar|dollars?|euros?|bucks)\b")
_OTHER_UNITS = (
    r"mins?|minutes?|hrs?|hours?|seconds?|stars?|rating|spice(?: level)?|"
    r"quantity|items?|pieces?|servings?|portions?|people|persons?|dishes|calories?|kcal|kilocalories?|मिनट|घंटे"
)
_TIME_AFTER = re.compile(rf"\s*(?:{_OTHER_UNITS})\b")
_NON_MONEY_BEFORE = re.compile(rf"\b(?:{_OTHER_UNITS}|eta|delivery time)\s*$")
_DURATION_BEFORE = re.compile(r"\b\d+\s*(?:mins?|minutes?|मिनट)\s*$")
# A plural food subject can be generic or cuisine/diet-qualified. Its
# following bare comparator is a rupee filter, not a dish-count filter.
# Keep the grammar bounded to actual food qualifiers and read verbs; a
# count/number/quantity/unit phrase is never a browsing subject.
_FOOD_QUALIFIER = (
    r"(?:chinese|south indian|north indian|street food|seafood|biryani|desserts?|"
    r"healthy|vegetarian|veg|non[ -]?veg(?:etarian)?|eggetarian|jain|vegan|"
    r"spicy|mild|tasty|delicious|popular|cheap|affordable|sweet|savoury|savory)"
)
_READ_COUNT = r"(?:[1-9]\d?|one|two|three|four|five|ek|do|teen|chaar)"
_GENERIC_READ_PRICE_SUBJECT = re.compile(
    r"^(?:(?:hi|hello|hey|namaste)[,!.]?\s+)?(?:(?:please|now)\s+)?"
    r"(?:(?:can|could|would|may)\s+(?:you|i|we)\s+)?"
    r"(?:show|find|list|suggest|recommend|get|have)\s+"
    r"(?:(?:me|us)\s+)?(?:(?:some|any|all|available)\s+)?"
    rf"(?:{_READ_COUNT}\s+)?(?:dishes|items)\s*$"
)
_QUALIFIED_FOOD_PRICE_SUBJECT = re.compile(
    rf"(?<!\w)(?:{_FOOD_QUALIFIER}\s+){{1,4}}(?:dishes|items)\s*$"
)
_COUNT_SUBJECT_CUE = re.compile(
    r"\b(?:(?:total\s+)?(?:number|count|quantity)\s+of\b|how\s+many\b)"
)
_COUNT_CLAUSE_BREAK = re.compile(
    r"[,;.!?।]|\b(?:and|but|then)\s+(?=(?:please\s+)?(?:show|find|list|suggest|recommend)\b)"
)


def _non_money_before(before):
    # Inspect the local culinary noun phrase, not an arbitrary fixed tail
    # or a list of conversational introductions. A greeting, modal request,
    # or negated action does not change the numeric role of "Chinese dishes
    # under 400". Explicit count/quantity phrases remain non-money. This
    # parser never grants add/order authority; action polarity is separate.
    if not _NON_MONEY_BEFORE.search(before):
        return False
    if _GENERIC_READ_PRICE_SUBJECT.fullmatch(before.strip()):
        return False
    qualified = _QUALIFIED_FOOD_PRICE_SUBJECT.search(before)
    if qualified is None:
        return True
    # A count head can govern the culinary noun across modifiers such as
    # "number of available/very tasty Chinese dishes". A separate authored
    # browse clause begins a different numeric role.
    count_head = _COUNT_CLAUSE_BREAK.split(before[:qualified.start()])[-1]
    return bool(_COUNT_SUBJECT_CUE.search(count_head))
_UNIT_SCOPE = re.compile(
    r"\b(?:per\s+(?:item|person|serving|portion|dish|piece|plate|head)|each|apiece)\b"
)
_TOTAL_SCOPE = re.compile(
    r"\b(?:in total|total|overall|whole order|whole cart|whole basket|for both of us)\b"
)
_REMAINING_SCOPE = re.compile(
    r"\b(?:remaining|leftover|left in (?:my|the|our) budget)\b"
)
_FAULT = "Please specify a valid price range in Indian rupees."
_SCOPE_FAULT = "Do you mean a total amount for this selection, an amount per item, or the remaining cart budget?"

_PREFIX = (
    (
        "upper",
        r"within(?:\s+(?:(?:my|our|the)\s+)?remaining(?:\s+budget)?)?|up\s*to|at most|upto|no more than|not more than|(?:not|no) (?:over|above|greater than|higher than)|do not exceed|don't exceed|not exceeding|never exceed|cap(?:\s+(?:it|the price|my budget))?\s+(?:at|to|of)|maximum|max|budget(?:\s+(?:of|is|at))?|<=|≤",
    ),
    (
        "lower",
        r"at least|no less than|not less than|no fewer than|not fewer than|(?:not|no) (?:under|below|lower than|cheaper than)|minimum|min|>=|≥",
    ),
    (
        "upper_strict",
        r"under|below|less than|fewer than|lower than|cheaper than|<(?!=)",
    ),
    ("lower_strict", r"over|above|more than|greater than|>(?!=)"),
    ("exact", r"exactly|equal to"),
)
_SUFFIX = (
    # Negated comparisons first: "180 se kam nahi" is a floor, not
    # a ceiling; similarly "180 se upar nahi" is a ceiling.
    (
        "lower",
        r"(?:ke\s+(?:under|andar)|se\s+(?:kam|neeche|niche|neche))\s+(?:nahi|nahin|nhi|mat|नहीं|मत)",
    ),
    (
        "upper",
        r"se\s+(?:upar|uper|zyada|jyaada|jyada|adhik)\s+(?:nahi|nahin|nhi|mat|नहीं|मत)",
    ),
    ("upper_strict", r"ke\s+under|ke\s+andar|se\s+(?:kam|neeche|niche|neche)"),
    ("upper", r"tak|max|budget|or\s+(?:less|under|below)"),
    ("lower_strict", r"se\s+(?:upar|uper|zyada|jyaada|jyada|adhik)"),
    ("lower", r"or\s+(?:more|above)|ya\s+(?:zyada|jyada)"),
)
# Scan the exact unread remainder after removing successfully parsed money
# spans. A second explicit comparison with unsupported/verbal amount must not
# be discarded simply because the first bound was valid.
_RESIDUAL_CUE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(f"(?:{phrase})" for _, phrase in (*_PREFIX, *_SUFFIX))
    + r"|between|cap|price range)(?!\w)"
)
_WORD_NUMBER = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|ek|do|teen|"
    r"char|chaar|paanch|sau)"
)
_OTHER_VALUE = rf"(?:[+-]?\d+(?:\.\d+)?|{_WORD_NUMBER}(?:[- ]+{_WORD_NUMBER})*)"
_ATTACHED_CUE = re.compile(
    rf"(?<!\w)(?:maximum|max|minimum|min|cap|under|over|below|above|budget)"
    rf"(?=(?:[+-]?\d|{_WORD_NUMBER}))"
)
_SYMBOL_CUE = re.compile(r"[<>≤≥]")
_OTHER_OPERAND = re.compile(
    rf"\s*(?:{_OTHER_VALUE}(?:\s*(?:[-–—]|\b(?:and|to)\b)\s*{_OTHER_VALUE})?\s+)?"
    rf"(?:{_OTHER_UNITS}|eta|delivery time)\b"
)
_OTHER_RANGE_AFTER = re.compile(
    rf"\s*(?:[-–—]|\bto\b)\s*{_OTHER_VALUE}\s*(?:{_OTHER_UNITS})\b"
)


def _unresolved_comparison(subject, spans):
    # Marker preserves adjacency to parsed clauses so ordinary scope labels
    # such as "price range [valid range]" are not treated as a second bound.
    remainder = subject
    for start, end in sorted(spans, reverse=True):
        remainder = remainder[:start] + " \x00 " + remainder[end:]
    # "Within my remaining budget" is an explicit request to use the live
    # remaining balance, not an unsupported verbal amount. Keep any actual
    # unresolved operand (e.g. "remaining budget of fifty") for rejection.
    scope_phrase = re.compile(
        r"\b(?:(?:within|under|with|using)\s+)?(?:(?:my|our|the)\s+)?"
        r"(?:remaining|leftover)\s+(?:budget|money|balance)\b"
    )
    for match in reversed(list(scope_phrase.finditer(remainder))):
        following = remainder[match.end() :]
        if not re.match(
            rf"\s*(?:(?:of|is|at|to)\s+)?(?:₹|rs\.?\s*\d|inr\s*\d|"
            rf"[+-]?\d|{_WORD_NUMBER}\b)",
            following,
        ):
            remainder = remainder[: match.start()] + " " + following
    # A recognized number followed by an unparsed fractional continuation
    # is malformed as a rupee cap. Allow conventional ₹250/- punctuation,
    # and don't reject a slash-containing dish name elsewhere in the request.
    if re.search(r"\x00\s*[/⁄:]\s*\d", remainder):
        return True
    cues = sorted(
        [
            *_RESIDUAL_CUE.finditer(remainder),
            *_ATTACHED_CUE.finditer(remainder),
            *_SYMBOL_CUE.finditer(remainder),
        ],
        key=lambda match: match.start(),
    )
    for match in cues:
        before = remainder[max(0, match.start() - 48) : match.start()]
        after = remainder[match.end() :]
        cue = match.group().strip()
        # After removing prices, a number immediately before 'min' marks
        # minutes regardless of the following language. A prefix such as
        # 'min ₹180' still needs a valid amount. Never skip a separate cue.
        if cue == "min" and re.search(r"\b\d+\s*$", before):
            continue
        if _DURATION_BEFORE.search(before):
            # A time suffix ("30min se kam") qualifies the duration.
            # A separate unresolved price prefix must still be clarified.
            if any(re.fullmatch(pattern, cue) for _, pattern in _SUFFIX):
                continue
            if not _OTHER_OPERAND.match(after):
                return True
        if _non_money_before(remainder[:match.start()]) or _OTHER_OPERAND.match(after):
            continue
        if cue in {"price range", "budget"} and re.match(r"\s*\x00", after):
            continue
        if (
            cue == "budget"
            and re.search(r"\x00\s*(?:total\s*)?$", before)
            and not after.strip(" .,!?:;")
        ):
            continue
        # An unknown/unfinished comparison is ambiguity, not permission to
        # use a wider first bound. Clarifying is safe for read and write.
        return True
    return False


_FILLER = {
    "a",
    "an",
    "the",
    "what",
    "how",
    "about",
    "anything",
    "something",
    "options",
    "option",
    "ones",
    "one",
    "more",
    "show",
    "find",
    "suggest",
    "recommend",
    "me",
    "you",
    "can",
    "could",
    "would",
    "do",
    "have",
    "please",
    "same",
    "instead",
    "actually",
    "no",
    "yes",
    "okay",
    "ok",
    "good",
    "great",
    "and",
    "but",
    "or",
    "aur",
    "ab",
    "badhiya",
    "hai",
    "kya",
    "acha",
    "achha",
    "accha",
    "thik",
    "theek",
    "haan",
    "nahi",
    "nahin",
    "kuch",
    "kuchh",
    "bhi",
    "chahiye",
    "wala",
    "mein",
    "now",
    "only",
    "under",
    "over",
    "price",
    "range",
    "total",
    "overall",
    "remaining",
    "budget",
    "per",
    "item",
    "each",
    "for",
    "it",
    "these",
    "those",
    "also",
}


def normalize_money_text(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    for old, new in (
        ("कम से कम", "at least"),
        ("ज़्यादा से ज़्यादा", "at most"),
        ("ज्यादा से ज्यादा", "at most"),
        ("के अंदर", "ke andar"),
        ("से नीचे", "se neeche"),
        ("से कम", "se kam"),
        ("से ऊपर", "se upar"),
        ("से ज़्यादा", "se zyada"),
        ("से ज्यादा", "se zyada"),
        ("तक", "tak"),
        ("रुपये", "rupees"),
        ("रुपए", "rupees"),
        ("पैसे", "paise"),
        ("लाख", "lakh"),
        ("प्रति व्यक्ति", "per person"),
        ("प्रति आइटम", "per item"),
        ("कुल", "total"),
        ("और", "aur"),
    ):
        text = text.replace(old, new)
    # Romanized rupee units immediately after a numeric operand. Never
    # rewrite a similarly named restaurant or free-standing topic.
    text = re.sub(r"(?<=\d)\s*(?:rupaye|rupay|rupaiye|rupaya)(?!\w)", " rupees", text)
    return text


_FOOD_NEGATED_COMPARISON = re.compile(
    r"\bno\s+(?:(?P<direction>more|greater|higher|less|lower|fewer)\s+than|(?P<short>over|above|under|below))\b",
    re.IGNORECASE,
)
_FOOD_COUNT_OPERAND = re.compile(
    rf"\s*(?:(?:max(?:imum)?|min(?:imum)?|around|approx(?:imately)?)\s+)?"
    rf"(?:(?:{_CUR}|[$€£¥]|usd|eur|gbp)\s*)?"
    rf"(?:[+-]?\d[\d,._/⁄-]*|(?:a\s+)?(?:half|{_WORD_NUMBER})(?:[- ]+{_WORD_NUMBER})*)"
)
_FOOD_NEXT_CLAUSE = (
    r"(?:no|not|without|avoid|exclude|allergic|under|below|above|over|within|"
    r"at\s+(?:most|least)|cap|max(?:imum)?|min(?:imum)?|show|find|recommend|"
    r"desserts?|sweets?|something|anything|please)\b"
)
_FOOD_SAFE_CONTEXT = re.compile(
    rf"^(?:$|[.!?;]\s*$|[;,]\s*(?:$|{_FOOD_NEXT_CLAUSE})|"
    rf"(?:and|aur|or|but)\s+{_FOOD_NEXT_CLAUSE}|"
    r"please\b|instead\b|total\b|each\b|budget\b|"
    r"per\s+(?:item|person|dish|piece|plate|head)\b(?!\s+of\s+\w)|"
    r"for\s+(?:\d+|two|three|four|(?:this|the|my|our)\s+(?:meal|order|cart|basket))\b|"
    rf"{_FOOD_NEXT_CLAUSE})"
)
# Compact delivery units need the same narrow comparator disambiguation.
# A trailing named ingredient ("5 m of cake", "5 peanuts") is not
# silently suppressed. A standalone/temporal/non-food continuation or
# independent new clause cannot be an ingredient name for this comparator.
_FOOD_COMPACT_TIME = re.compile(
    r"^[hms](?![\w\u0900-\u097f])\s*(?:$|[.!?;]\s*$|"
    r"(?:mein|me|mai|में|ke andar|ke under|tak|तक|please|from now)(?![\w\u0900-\u097f])|"
    r"(?:[,;]|\b(?:and|aur|but|or|ya)\b|या)\s*(?:no|without|avoid|exclude|show|find|under|within|above|below|cap|max|min)\b|"
    r"(?:under|within|above|below|cap|max|min)\b|"
    r"(?:near|of|from|away from)\s+(?:my|our|the)\s+(?:location|address|home)\b)"
)
# Explicit second numeric role after a compact time operand. Require
# a complete count/duration/etc unit and a safe clause ending. A food
# continuation ("2 servings of cashews", "2 peanuts") is still ambiguous
# food evidence, not a numeric-role exception.
_FOOD_COMPACT_SECOND_ROLE = re.compile(
    rf"^[hms](?![\w\u0900-\u097f])\s*"
    rf"(?:[,;]|\b(?:and|aur|but|or|ya)\b|या|और)\s*"
    rf"(?:[+-]?\d[\d,._/⁄-]*|{_WORD_NUMBER}(?:[- ]+{_WORD_NUMBER})*)\s*"
    rf"(?:{_OTHER_UNITS}|[hms])(?![\w\u0900-\u097f])"
    rf"\s*(?:$|[.!?;]\s*$|(?:mein|me|mai|में|tak|तक|please)(?![\w\u0900-\u097f])|"
    rf"(?:[,;]|\b(?:and|aur|but|or|ya)\b|या|और)\s*(?:with\s+)?"
    rf"(?:no|without|avoid|exclude|show|find|under|within|above|below|cap|max|min)\b)"
)
_FOOD_BROWSE_BOUNDARY = re.compile(
    rf",\s+(?=(?:desserts?|sweets?|meetha|mithai)\s+"
    rf"(?:at\s+(?:most|least)|under|above|over|below|within|between)\s+"
    rf"(?:{_CUR}|[+-]?\d|{_WORD_NUMBER}\b))",
    re.IGNORECASE,
)


def neutralize_price_comparators_for_food(text: str) -> str:
    """Prevent a clear numeric comparison from becoming a food exclusion.

    Only rewrite the exact comparator cue (not the amount, ingredients or
    other clauses). A quantity of a named food with no clear monetary unit
    remains subject to conservative allergy parsing. Unsupported/verbal
    price operands are still rejected by parse_money; they must not create
    an unrelated durable food hold before pricing interpretation runs.
    """

    def replace(match):
        tail = normalize_money_text(text[match.end() :])
        operand = _FOOD_COUNT_OPERAND.match(tail)
        if not operand:
            # An unfinished comparison alone is not an ingredient name.
            if tail.strip(" .,!?:;"):
                return match.group()
        else:
            rest = tail[operand.end() :].strip()
            unit = re.match(rf"(?:{_UNIT})\b", rest)
            explicit_money = bool(
                _CURRENCY_RE.search(operand.group())
                or _FOREIGN_RE.search(operand.group())
                or (unit and _CURRENCY_RE.search(unit.group()))
            )
            if (
                not explicit_money
                and not _FOOD_SAFE_CONTEXT.match(rest)
                and not _FOOD_COMPACT_TIME.match(rest)
                and not _FOOD_COMPACT_SECOND_ROLE.match(rest)
            ):
                other = re.match(rf"(?:{_OTHER_UNITS})\b", rest)
                if not other:
                    return match.group()
                # "no more than 2 portions of peanuts" may be a real food
                # constraint, not an amount of money. Don't erase its cue.
                if re.match(r"\s+of\s+\w", rest[other.end() :]):
                    return match.group()
        direction = (match["direction"] or match["short"]).casefold()
        return (
            "at most"
            if direction in {"more", "greater", "higher", "over", "above"}
            else "at least"
        )

    normalized = _FOOD_NEGATED_COMPARISON.sub(replace, text)

    def separate_browse(match):
        # A following category with an explicit price comparison is a new
        # browse clause, not another item in a coordinated avoidance list.
        # Keep the category itself, and never split a bare unknown ingredient.
        if re.search(
            r"\b(?:no|without|avoid|exclude|allergic to)\s+\w",
            normalized[: match.start()],
            re.IGNORECASE,
        ):
            return "; "
        return match.group()

    return _FOOD_BROWSE_BOUNDARY.sub(separate_browse, normalized)


def _amount(token):
    match = _AMOUNT_RE.fullmatch(token.strip())
    if not match:
        raise ValueError(_FAULT)
    numeric = match["num"]
    if "," in numeric and not re.fullmatch(
        r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})*,\d{3})(?:\.\d+)?",
        numeric,
    ):
        raise ValueError(_FAULT)
    numeric = numeric.replace(",", "")
    if len(numeric) > 22:
        raise ValueError(_FAULT)
    try:
        value = Decimal(numeric)
    except InvalidOperation as exc:
        raise ValueError(_FAULT) from exc
    unit = (match["unit"] or "").strip()
    if unit in {"paise", "paisa"}:
        if match["cur"]:
            raise ValueError(_FAULT)
        value /= 100
    elif unit in {"lakh", "lakhs", "lac", "lacs"}:
        value *= 100000
    elif unit in {"crore", "crores"}:
        value *= 10000000
    elif unit in {"k", "thousand"}:
        value *= 1000
    if not 0 <= value <= MAX_RUPEES:
        raise ValueError(_FAULT)
    return value


def _bounds(kind, value):
    floor = int(value.to_integral_value(rounding=ROUND_FLOOR))
    ceil = int(value.to_integral_value(rounding=ROUND_CEILING))
    if kind == "upper":
        return None, floor
    if kind == "upper_strict":
        return None, ceil - 1
    if kind == "lower":
        return ceil, None
    if kind == "lower_strict":
        return floor + 1, None
    return ceil, floor


def _scope(text):
    # Explicitly negated unit wording does not contradict the total.
    considered = re.sub(
        r"\bnot\s+(?:per\s+(?:person|item|serving|portion|dish|piece|plate|head)|each|apiece)\b",
        "",
        text,
    )
    scopes = [
        scope
        for pattern, scope in (
            (_UNIT_SCOPE, "unit"),
            (_TOTAL_SCOPE, "total"),
            (_REMAINING_SCOPE, "remaining"),
        )
        if pattern.search(considered)
    ]
    if len(scopes) > 1:
        # "remaining total budget" means remaining, not two independent scopes.
        if set(scopes) == {"remaining", "total"}:
            return "remaining", True
        raise ValueError(_SCOPE_FAULT)
    return (scopes[0], True) if scopes else ("total", False)


def parse_money(text: str) -> MoneyParse:
    original_subject = normalize_money_text(text)
    # Classify the entire time clause before parsing any price operand. In
    # "within 30 to 40 minutes" both numbers and the comparator belong to
    # ETA. Mask with equal-length spaces so remaining money offsets stay
    # valid and the original residue can preserve the authored time clause.
    duration = parse_duration(original_subject)
    if duration.error:
        return MoneyParse(error=duration.error)
    subject = duration.masked()
    if _FOREIGN_RE.search(original_subject):
        return MoneyParse(
            error="Please use an amount in Indian rupees (INR); I cannot assume a currency conversion."
        )
    if re.search(
        r"\bper\s+(?:kg|kilogram|gram|litre|liter|ml|ounce|pound)s?\b", subject
    ):
        return MoneyParse(
            error="Please use a price per item or total in Indian rupees; weight pricing is not supported."
        )
    if re.search(r"\b(?:around|approximately|approx)\s+(?:₹|rs\.?|inr)\s*\d", subject):
        return MoneyParse(
            error="Do you want an upper, lower, or exact price in rupees?"
        )
    spans = []
    lows, highs = [], []
    comparators = []
    explicit_currency = bool(_CURRENCY_RE.search(original_subject))

    def available(start, end):
        return not any(
            start < other_end and end > other_start for other_start, other_end in spans
        )

    def non_money(match):
        before = subject[:match.start()]
        fragment = match.group()
        return not _CURRENCY_RE.search(fragment) and (
            _TIME_AFTER.match(subject[match.end() :])
            or _OTHER_RANGE_AFTER.match(subject[match.end() :])
            or (_non_money_before(before) and not _DURATION_BEFORE.search(before))
        )

    def commit(match, bounds, *, comparator=True):
        if not available(*match.span()) or non_money(match):
            return
        lo, hi = bounds()
        if lo is not None:
            lows.append(lo)
        if hi is not None:
            highs.append(hi)
        spans.append(match.span())
        comparators.append(comparator)

    try:
        # Process a complete pair first; the bounds must intersect, never
        # silently reorder the amounts or ignore the second operand.
        pair_re = re.compile(
            rf"\b(?:between\s+(?P<a>{_AMT})\s+and\s+(?P<b>{_AMT})|from\s+(?P<c>{_AMT})\s+to\s+(?P<d>{_AMT})){_END}"
        )
        for m in pair_re.finditer(subject):
            commit(
                m,
                lambda m=m: (
                    _bounds("lower", _amount(m["a"] or m["c"]))[0],
                    _bounds("upper", _amount(m["b"] or m["d"]))[1],
                ),
            )
        bare_pair_re = re.compile(
            rf"(?<![\w.])(?P<a>{_AMT})\s*(?:[-–—]|\s+to\s+)\s*(?P<b>{_AMT}){_END}"
        )
        for m in bare_pair_re.finditer(subject):
            if not available(*m.span()) or non_money(m):
                continue
            if not _CURRENCY_RE.search(m.group()) and not re.search(
                r"\b(?:price|budget|rupees?)\b", subject
            ):
                if not non_money(m):
                    raise ValueError(
                        "Do you mean a price range in rupees or a quantity range?"
                    )
                continue
            if _CURRENCY_RE.search(m.group()) or re.search(
                r"\b(?:price|budget|rupees?)\b", subject
            ):
                commit(
                    m,
                    lambda m=m: (
                        _bounds("lower", _amount(m["a"]))[0],
                        _bounds("upper", _amount(m["b"]))[1],
                    ),
                )
        for kind, phrase in _PREFIX:
            pattern = re.compile(rf"(?<!\w)(?:{phrase})\s*(?P<a>{_AMT}){_END}")
            for m in pattern.finditer(subject):
                if available(*m.span()) and not non_money(m):
                    before = subject[max(0, m.start() - 48) : m.start()]
                    if re.search(
                        r"\b(?:not|no|never|don't|do not)\s+(?:(?:want|go|spend|pay|wanting|going|spending|paying)\s+)?$",
                        before,
                    ):
                        raise ValueError(
                            "Please specify the intended lower or upper price limit without ambiguity."
                        )
                commit(m, lambda m=m, kind=kind: _bounds(kind, _amount(m["a"])))
        for kind, phrase in _SUFFIX:
            pattern = re.compile(rf"(?<![\w.])(?P<a>{_AMT})\s*(?:{phrase})\b")
            for m in pattern.finditer(subject):
                commit(m, lambda m=m, kind=kind: _bounds(kind, _amount(m["a"])))
        # A bare explicitly denominated rupee amount or "200 in total" means
        # an inclusive ceiling, not an invented exact price or quantity.
        bare = re.compile(rf"(?<![\w.])(?P<a>{_AMT}){_END}")
        for m in bare.finditer(subject):
            following = subject[m.end() :]
            if _CURRENCY_RE.search(m.group()) or re.match(
                r"\s*(?:in total|total|remaining budget)\b", following
            ):
                commit(
                    m, lambda m=m: _bounds("upper", _amount(m["a"])), comparator=False
                )
        scope, explicit_scope = _scope(subject)
        if _unresolved_comparison(subject, spans):
            raise ValueError(
                "Please give each price limit as a numerical amount in Indian rupees."
            )
        if not spans:
            if explicit_currency:
                return MoneyParse(error=_FAULT)
            verbal = re.search(
                r"\b(?:under|below|above|over|within|budget|at least|at most|between)\s+"
                r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|"
                r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|ek|do|teen|sau)\b"
                r"(?!\s+(?:mins?|minutes?|hours?|seconds?)\b)",
                subject,
            )
            malformed = re.search(
                r"\b(?:under|below|above|over|within|budget)\s*[.,]\d", subject
            )
            if verbal or malformed:
                return MoneyParse(
                    error="Please specify the numerical price amount in Indian rupees."
                )
            # "remaining budget" is meaningful even without a numeric amount.
            if scope == "remaining":
                return MoneyParse(money=MoneyRange(scope=scope), explicit_scope=True)
            return MoneyParse()
        spans.sort()
        # An explicit choice between a time limit and a price limit is not
        # permission to supply both, or silently drop either. The duration
        # parser has already consumed true suffixes such as "30 min or less".
        typed_spans = sorted(
            [(start, end, "money") for start, end in spans]
            + [(start, end, "time") for start, end in duration.spans]
        )
        if any(
            role != next_role and re.search(r"\b(?:or|ya|या)\b", original_subject[end:next_start])
            for (_, end, role), (next_start, _, next_role) in pairwise(typed_spans)
        ):
            raise ValueError("Do you mean both a price limit and a maximum delivery time?")
        if any(
            re.search(r"\bor\b", subject[end:next_start])
            for (_, end), (next_start, _) in pairwise(spans)
        ):
            raise ValueError(
                "Do you want one price range? Please specify the lower and upper amounts."
            )
        minimum = max(lows) if lows else None
        maximum = min(highs) if highs else None
        if (
            (maximum is not None and maximum < 0)
            or (minimum is not None and maximum is not None and minimum > maximum)
            or (minimum is not None and minimum > MAX_RUPEES)
        ):
            raise ValueError(
                "Those price limits do not leave a feasible INR range. Which limit should I change?"
            )
        # Do not treat another malformed currency expression as absent.
        residue = original_subject
        for start, end in reversed(spans):
            residue = residue[:start] + " " + residue[end:]
        if _CURRENCY_RE.search(residue):
            raise ValueError(_FAULT)
        if re.search(
            r"\b(?:and|aur|or|but)\s+[+-]?\d+(?:\.\d+)?\s*(?:please)?[.!? ]*$", residue
        ):
            raise ValueError(
                "Please tell me which amount is the lower or upper price limit."
            )
        filler = _UNIT_SCOPE.sub(
            "", _TOTAL_SCOPE.sub("", _REMAINING_SCOPE.sub("", residue))
        )
        words = re.findall(r"\w+", filler)
        return MoneyParse(
            money=MoneyRange(minimum=minimum, maximum=maximum, scope=scope),
            explicit_min=bool(lows),
            explicit_max=bool(highs),
            explicit_scope=explicit_scope,
            explicit_comparator=any(comparators),
            residue=residue,
            money_only=all(word in _FILLER for word in words),
        )
    except ValueError as problem:
        return MoneyParse(error=str(problem))


def merge_money(previous: MoneyRange | None, parsed: MoneyParse):
    """Apply explicitly changed bounds; never reinterpret old units."""
    if parsed.error:
        raise ValueError(parsed.error)
    if parsed.money is None:
        return previous
    update = parsed.money
    if previous is None:
        return update
    scope = update.scope if parsed.explicit_scope else previous.scope
    if scope != previous.scope:
        return MoneyRange(minimum=update.minimum, maximum=update.maximum, scope=scope)
    return MoneyRange(
        minimum=update.minimum if parsed.explicit_min else previous.minimum,
        maximum=update.maximum if parsed.explicit_max else previous.maximum,
        scope=scope,
    )


def additional_browse(text: str) -> bool:
    """An explicitly additive browse is constrained by the actual remaining basket."""
    subject = normalize_money_text(text)
    return bool(
        _REMAINING_SCOPE.search(subject)
        or re.search(
            r"\b(?:one more(?!\s+options?\b)|add another|additional (?:dish|item)|add[- ]on|"
            r"(?:can|could|may) (?:i|we) add|(?:i|we) (?:can|could) add|to add|add to (?:my|the|our|existing) cart|"
            r"aur ek|ek aur)\b",
            subject,
        )
    )


@dataclass(frozen=True)
class BrowseQuantity:
    quantity: int | None = None
    explicit: bool = False
    error: str | None = None


_COUNT_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "ek": 1,
    "do": 2,
    "teen": 3,
    "char": 4,
    "chaar": 4,
    "paanch": 5,
    "panch": 5,
    "chhe": 6,
    "saat": 7,
    "aath": 8,
    "nau": 9,
    "das": 10,
    "एक": 1,
    "दो": 2,
    "तीन": 3,
    "चार": 4,
    "पांच": 5,
    "पाँच": 5,
    "छह": 6,
    "सात": 7,
    "आठ": 8,
    "नौ": 9,
    "दस": 10,
}
_COUNT_NUMBER = r"[+-]?\d+(?:(?:\s*[,٬_]\s*|\s+(?=\d))\d+)*(?:\.\d+)?"
_COUNT = rf"(?:{_COUNT_NUMBER}|{'|'.join(map(re.escape, _COUNT_WORDS))})"


def parse_browse_quantity(text: str) -> BrowseQuantity:
    """Extract explicit quantity evidence for read-only slots, not mutations."""
    s = normalize_money_text(text)
    parsed = parse_money(text)
    # Remove recognized money expressions to keep a price from becoming
    # a count; a user can independently name the quantity before/after price.
    if parsed.money and parsed.residue:
        s = parsed.residue
    duration = parse_duration(s)
    if duration.error:
        return BrowseQuantity(error=duration.error)
    s = duration.masked()
    # Read requests use an exact count. A clearly authored quantity range
    # cannot be silently collapsed into its first endpoint or interpreted as
    # a rupee comparison; ask for a single whole count instead.
    if re.search(
        rf"(?<!\w){_COUNT}\s*(?:[-–—]|\b(?:to|and)\b)\s*{_COUNT}\s+(?:items?|pieces?|servings?|portions?|people|persons?)\b"
        rf"|\b(?:for|quantity(?:\s+of)?)\s+{_COUNT}\s*(?:[-–—]|\b(?:to|and)\b)\s*{_COUNT}(?![\w.])",
        s,
    ):
        return BrowseQuantity(explicit=True, error="Which single whole quantity should I use?")
    candidates = []
    patterns = (
        rf"(?<!\w)(?:for|quantity(?:\s+of)?|do\s+you\s+have|(?:show|find|suggest|recommend|get|order|add)(?:\s+(?:me|us))?)\s+(?P<n>{_COUNT})(?![\w.]|,\d)",
        rf"^\s*(?P<n>{_COUNT})(?![\w.]|,\d)\s+(?!kar\b|se\b|ke\b|tak\b)",
        rf"(?<!\w)(?P<n>{_COUNT})\s+(?:items?|pieces?|servings?|portions?|people|persons?)\b",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, s):
            if re.match(
                r"\s*(?:rupees?|inr|rs\.?|paise|lakhs?|mins?|minutes?|hours?|मिनट|घंटे|spice|rating|₹)\b",
                s[match.end() :],
            ):
                continue
            raw = match["n"]
            if raw == "do" and re.match(
                r"\s+(?:you|we|i|they|these|those|not|any|have|know|think|need|want)\b",
                s[match.end("n"):],
            ):
                # The English auxiliary "do you ...?" is not the Hindi
                # count two. A real "do dessert"/"do logon" remains valid.
                continue
            if raw in _COUNT_WORDS:
                value = _COUNT_WORDS[raw]
            elif re.fullmatch(r"\d+", raw):
                if len(raw) > 3:
                    return BrowseQuantity(
                        explicit=True, error="Choose a whole quantity from 1 to 100."
                    )
                value = int(raw)
            else:
                return BrowseQuantity(
                    explicit=True, error="Choose a whole quantity from 1 to 100."
                )
            if not 1 <= value <= 100:
                return BrowseQuantity(
                    explicit=True, error="Choose a whole quantity from 1 to 100."
                )
            candidates.append(value)
    if not candidates:
        return BrowseQuantity()
    if len(set(candidates)) != 1:
        return BrowseQuantity(explicit=True, error="Which quantity should I use?")
    return BrowseQuantity(quantity=candidates[0], explicit=True)


def candidate_unit_bounds(
    money: MoneyRange | None,
    quantity: int,
    *,
    cap: int | None = None,
    basket_total: int = 0,
    basket_budget: int | None = None,
    add_on: bool = False,
):
    """Return inclusive per-unit bounds before ranking; -1 maximum is impossible.

    For general discovery, a saved profile budget is intentionally soft. An
    explicit additional-dish browse instead uses the available basket balance
    and keeps the existing whole-order cap. A total-scoped additional budget
    includes existing lines; a unit-scoped or remaining amount is not a new
    whole-order restriction.
    """
    if type(quantity) is not int or not 1 <= quantity <= 100:
        raise ValueError("Choose 1 to 100 items.")
    if add_on:
        if basket_budget is None:
            raise ValueError("Check the current cart budget first.")
        allowed = min(basket_budget, cap) if cap is not None else basket_budget
        remaining = max(0, allowed - basket_total)
        lo, hi = None, remaining // quantity
        if money:
            if money.scope == "total":
                adjusted_min = (
                    max(0, money.minimum - basket_total)
                    if money.minimum is not None
                    else None
                )
                adjusted_max = (
                    money.maximum - basket_total if money.maximum is not None else None
                )
                if adjusted_max is not None and adjusted_max < 0:
                    return lo, -1
                lo = (
                    (adjusted_min + quantity - 1) // quantity
                    if adjusted_min is not None
                    else None
                )
                if adjusted_max is not None:
                    hi = min(hi, adjusted_max // quantity)
            else:
                mlo, mhi = money.unit_bounds(quantity, available=remaining)
                lo = mlo
                hi = min(hi, mhi) if mhi is not None else hi
        return lo, hi
    lo, hi = money.unit_bounds(quantity) if money else (None, None)
    if cap is not None:
        hi = cap // quantity if hi is None else min(hi, cap // quantity)
    return lo, hi


def money_action_residue(text: str) -> str:
    """Remove only server-validated price clauses from exact action syntax.

    The caller must still enforce the original typed range against the
    resolved dish and quantity. Do not remove action/venue/food clauses.
    """
    # Strip user-supplied trailing whitespace before parsing. Any later gap
    # following a connective is then evidence of a consumed money span, not
    # permission to finish an incomplete sentence for the user.
    parsed = parse_money(text.strip())
    if parsed.error:
        raise ValueError(parsed.error)
    if parsed.money is None:
        if re.search(r"\b(?:and|aur|or|but)[.!? ]*$", normalize_money_text(text).strip()):
            raise ValueError("Please finish the cart request before I change anything.")
        return text
    if not parsed.residue:
        # The only supported no-span range is an explicit remaining-budget
        # scope. Remove an exact terminal budget phrase, not arbitrary text.
        residue = normalize_money_text(text)
        if parsed.money.scope != "remaining":
            raise ValueError("Please clarify the exact price and item.")
        cleaned = re.sub(
            r"\s+(?:(?:using|within|with|from|for)\s+)?(?:(?:my|our|the)\s+)?"
            r"(?:remaining|leftover)\s+(?:cart\s+|order\s+)?budget(?:\s+please)?[.!? ]*$",
            "", residue,
        )
        if cleaned == residue:
            raise ValueError("Please clarify which remaining-budget amount applies to the item.")
        return cleaned.strip()

    residue = parsed.residue
    # A single explicit decimal bound is mathematically well-defined.
    # Multiple authored price clauses with a decimal and a corrective
    # connective remain ambiguous for a write; do not silently choose one.
    if (
        re.search(r"\b(?:but|and|aur|or)\s{2,}[.!? ]*$", residue)
        and re.search(r"\d+\.\d+", normalize_money_text(text))
    ):
        raise ValueError("Please confirm one exact price limit before I change the cart.")
    if parsed.explicit_scope:
        qualifiers = re.compile(
            r"(?:\bnot\s+)?(?:" + _UNIT_SCOPE.pattern + "|" + _TOTAL_SCOPE.pattern + "|" + _REMAINING_SCOPE.pattern + ")"
        )
        # The parser inserts whitespace only at the consumed numeric spans.
        # Remove a validated scope qualifier only adjacent to such a gap.
        # E.g. don't erase the word 'Total' from a requested venue name.
        pieces = list(qualifiers.finditer(residue))
        for match in reversed(pieces):
            left, right = residue[:match.start()], residue[match.end():]
            if re.search(r"\s{2,}$", left) or re.match(r"\s{2,}", right):
                residue = left + " " + right
    # A terminal conjunction left by two consumed price constraints is not
    # a second action. All other conjunctions/target words remain intact.
    residue = re.sub(r"\b(?:and|aur|or|but)\s{2,}[.!? ]*$", "", residue)
    residue = " ".join(residue.split()).strip()
    if re.search(r"\b(?:and|aur|or|but)[.!? ]*$", residue):
        raise ValueError("Please finish the cart request before I change anything.")
    return residue
