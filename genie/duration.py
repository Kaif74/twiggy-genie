"""User-grounded delivery durations, with complete normalized token spans.

Duration numbers must never be reinterpreted as rupees, quantities or venue
identifiers. An unsupported duration is an explicit clarification, not an
absent constraint. Catalogue ETA is a whole number of minutes; this parser
therefore stores an inclusive upper bound after exact decimal conversion.
"""

import re
import unicodedata
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation

_DURATION_FAULT = "Please specify the maximum delivery time in minutes, for example within 30 minutes."
_MAX_MINUTES = Decimal(1_000_000)

# Preserve spelling/script evidence and accept a bounded, explicit vocabulary.
# Other written numbers are clarified when a delivery-duration cue is present.
_SMALL = {
    "zero": 0,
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
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "ek": 1,
    "do": 2,
    "teen": 3,
    "char": 4,
    "chaar": 4,
    "paanch": 5,
    "panch": 5,
    "chhe": 6,
    "cheh": 6,
    "saat": 7,
    "aath": 8,
    "nau": 9,
    "das": 10,
    "pandrah": 15,
    "bees": 20,
    "bis": 20,
    "pachis": 25,
    "pachees": 25,
    "tees": 30,
    "tis": 30,
    "chalis": 40,
    "chaalis": 40,
    "paintalis": 45,
    "pachaas": 50,
    "pachas": 50,
    "saath": 60,
    "sau": 100,
    "शून्य": 0,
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
    "पंद्रह": 15,
    "पन्द्रह": 15,
    "बीस": 20,
    "पच्चीस": 25,
    "तीस": 30,
    "चालीस": 40,
    "पैंतालीस": 45,
    "पचास": 50,
    "साठ": 60,
    "सौ": 100,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_ONES = "|".join(
    k
    for k, v in _SMALL.items()
    if 1 <= v <= 9
    and k.isascii()
    and k
    in (
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
    )
)
_SMALL_PATTERN = "|".join(map(re.escape, sorted(_SMALL, key=len, reverse=True)))
_TENS_PATTERN = "|".join(_TENS)
_WORD_AMOUNT = rf"(?:(?:{_TENS_PATTERN})(?:[- ]+(?:{_ONES}))?|{_SMALL_PATTERN}|(?:a\s+)?half(?:\s+an?)?|aadha|adha|आधा|आधे|an?|(?:a\s+)?quarter(?:\s+of\s+an?)?)"
# Broad numeric token, then validate the whole token. A malformed decimal or
# fraction cannot fall back to a valid suffix (24.5, 24..5, 3/4).
_NUMBER_TOKEN = r"[+-]?(?:\d(?:[\d,._/⁄:]*)|[.,]\d[\d,._/⁄:]*)"
_AMOUNT = rf"(?:{_NUMBER_TOKEN}|{_WORD_AMOUNT})"
_LEFT_BOUNDARY = r"(?<![\w\u0900-\u097f.,/⁄:+-])"
_PAIR = re.compile(
    rf"{_LEFT_BOUNDARY}(?P<first>{_AMOUNT})\s*(?P<sep>[-–—]|\bto\b|\band\b)\s*(?P<last>{_AMOUNT})\s*$"
)
_SINGLE = re.compile(rf"{_LEFT_BOUNDARY}(?P<amount>{_AMOUNT})\s*$")

# A digit may touch the unit ("30min"). A word cannot hide a unit inside
# "admin", "minimum", etc. "min ₹180" is price syntax, not a duration.
_UNIT = re.compile(
    r"(?<![a-z_\u0900-\u097f])(?P<unit>minutes?|mins?|hours?|hrs?|seconds?|secs?|"
    r"मिनट|घंटे|घंटा|घण्टे|घण्टा|सेकंड|ghanta|ghante|sekand|h|m|s)(?![\w\u0900-\u097f])"
)
_CURRENCY_BEFORE = re.compile(r"(?:₹|[$€£¥]|\b(?:rs\.?|inr|usd|eur|gbp))\s*$")
_PREFIX = re.compile(
    r"(?<!\w)(?P<cue>(?:no|not)\s+(?:more|greater|higher|less|lower|fewer)\s+than|"
    r"(?:no|not)\s+(?:over|above|under|below)|do not exceed|don't exceed|not exceeding|never exceed|"
    r"at most|at least|less than|more than|lower than|greater than|higher than|fewer than|"
    r"within|under|below|before|over|above|after|up\s*to|max(?:imum)?|min(?:imum)?|"
    r"exactly|equal to|between|from|in|for|by|eta(?:\s+(?:of|is))?|delivery time(?:\s+(?:of|is))?|"
    r"कम से कम|ज़्यादा से ज़्यादा|ज्यादा से ज्यादा|<=|>=|≤|≥|<|>)\s*$"
)
_STRICT_PREFIX = {
    "under",
    "below",
    "before",
    "less than",
    "lower than",
    "fewer than",
    "<",
}
_UNSUPPORTED_PREFIX = {
    "at least",
    "over",
    "above",
    "after",
    "more than",
    "greater than",
    "higher than",
    "min",
    "minimum",
    "no less than",
    "not less than",
    "no lower than",
    "not lower than",
    "no fewer than",
    "not fewer than",
    "no under",
    "not under",
    "no below",
    "not below",
    "exactly",
    "equal to",
    ">=",
    ">",
    "≥",
    "कम से कम",
}
_SUFFIX = re.compile(
    r"\s+(?P<cue>"
    r"(?:se\s+(?:bhi\s+)?(?:kam|neeche|niche|pehle|pahle|upar|uper|zyada|jyaada|jyada|adhik)|"
    r"से\s+(?:कम|नीचे|पहले|ऊपर|ज़्यादा|ज्यादा))\s+(?:nahi|nahin|nhi|mat|नहीं|मत)"
    r"|se\s+(?:bhi\s+)?(?:kam|neeche|niche|pehle|pahle|upar|uper|zyada|jyaada|jyada|adhik)"
    r"|से\s+(?:कम|नीचे|पहले|ऊपर|ज़्यादा|ज्यादा)"
    r"|ke\s+(?:andar|under|bhitar)|के\s+(?:अंदर|भीतर)"
    r"|or\s+(?:less|under|below|more|above)|ya\s+(?:kam|zyada|jyada)|या\s+(?:कम|ज़्यादा|ज्यादा)"
    r"|tak|तक|mein|me|mai|में|के भीतर"
    r"|(?:max(?:imum)?|min(?:imum)?)\b(?=\s*(?:$|[,;.!?]))"
    r")(?![\w\u0900-\u097f])"
)
_STRICT_SUFFIX = re.compile(
    r"^(?:se\s+(?:bhi\s+)?(?:kam|neeche|niche|pehle|pahle)|से\s+(?:कम|नीचे|पहले))$"
)
_LATER_SUFFIX = re.compile(
    r"^(?:se\s+(?:bhi\s+)?(?:upar|uper|zyada|jyaada|jyada|adhik)|से\s+(?:ऊपर|ज़्यादा|ज्यादा))$"
)
_NEGATED_SUFFIX = re.compile(r"\s+(?:nahi|nahin|nhi|mat|नहीं|मत)$")
_UNSUPPORTED_SUFFIX = {
    "or more",
    "or above",
    "ya zyada",
    "ya jyada",
    "या ज़्यादा",
    "या ज्यादा",
    "min",
    "minimum",
}
_TIME_CONTEXT = re.compile(
    r"(?<!\w)(?:within|under|below|before|after|at most|at least|less than|more than|"
    r"delivery time|eta|in|for|between)\s+[^,;.!?]{1,45}$"
)
_UNSUPPORTED_WORD = re.compile(
    r"\b(?:few|several|couple|some|many|about|around|approximately|approx|almost|roughly)\s*$"
)
_COMPOUND_BEFORE = re.compile(rf"{_LEFT_BOUNDARY}{_AMOUNT}\s+and(?:\s+an?)?\s*$")
_COMPACT_UNITS = frozenset({"h", "m", "s"})
_COMPACT_TIME_CUES = frozenset(
    {
        "within",
        "in",
        "before",
        "by",
        "eta",
        "eta is",
        "eta of",
        "delivery time",
        "delivery time is",
        "delivery time of",
    }
)
_CLOCK_DEADLINE = re.compile(
    r"\b(?:by|before|at|no later than)\s+"
    r"(?:\d{1,2}\s*:\s*\d{2}(?:\s*(?:a\.?m|p\.?m))?|\d{1,2}\s*(?:a\.?m|p\.?m)|noon|midnight)\b"
)
_CLOCK_FAULT = "I can filter by minutes from now, not a clock time. What is your maximum delivery time in minutes?"
_CURRENCY_DURATION_FAULT = "That amount mixes a currency and a time unit. Please separate the INR price limit and delivery time."
_UNSUPPORTED_WITHOUT_UNIT = re.compile(
    r"\b(?:eta|delivery time)\s*(?:is\s+|of\s+|within\s+|under\s+|at most\s+)?\d+(?:\.\d+)?\s*$"
)


@dataclass(frozen=True)
class DurationParse:
    text: str
    maximum: int | None = None
    spans: tuple[tuple[int, int], ...] = ()
    error: str | None = None

    def masked(self) -> str:
        """Replace complete time spans by same-length spaces, preserving offsets."""
        out = self.text
        for start, end in reversed(self.spans):
            out = out[:start] + " " * (end - start) + out[end:]
        return out


def normalize_duration_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return "".join(
        str(unicodedata.decimal(ch)) if ch.isdecimal() else ch for ch in text
    )


def _amount(raw: str) -> Decimal:
    raw = " ".join(raw.split())
    if raw in _SMALL:
        return Decimal(_SMALL[raw])
    if raw in ("a", "an"):
        return Decimal(1)
    if raw in (
        "half",
        "half a",
        "half an",
        "a half",
        "a half a",
        "a half an",
        "aadha",
        "adha",
        "आधा",
        "आधे",
    ):
        return Decimal("0.5")
    if raw in (
        "quarter",
        "quarter of a",
        "quarter of an",
        "a quarter",
        "a quarter of a",
        "a quarter of an",
    ):
        return Decimal("0.25")
    words = re.split(r"[- ]+", raw)
    if words[0] in _TENS and (
        len(words) == 1
        or (len(words) == 2 and words[1] in _SMALL and 1 <= _SMALL[words[1]] <= 9)
    ):
        return Decimal(_TENS[words[0]] + (_SMALL[words[1]] if len(words) == 2 else 0))
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", raw) or len(raw) > 22:
        raise ValueError(_DURATION_FAULT)
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError(_DURATION_FAULT) from exc
    if not 0 <= value <= _MAX_MINUTES:
        raise ValueError(_DURATION_FAULT)
    return value


def _factor(unit: str) -> Decimal:
    if unit == "h" or unit.startswith(("hour", "hr", "घंट", "घण्ट", "ghant")):
        return Decimal(60)
    if unit == "s" or unit.startswith(("sec", "सेकंड", "sekand")):
        return Decimal(1) / Decimal(60)
    return Decimal(1)


def parse_duration(text: str) -> DurationParse:
    """Derive a maximum and token spans, or a focused clarification.

    A range with an explicit time unit uses the upper endpoint. A lower-only
    or exact-time restriction cannot be represented by this platform's
    maximum-ETA slot; do not reinterpret it or silently ignore it.
    """
    s = normalize_duration_text(text)
    if _CLOCK_DEADLINE.search(s):
        return DurationParse(s, error=_CLOCK_FAULT)
    limits = []
    spans = []
    previous_factor = None
    try:
        for unit_match in _UNIT.finditer(s):
            left = s[: unit_match.start()]
            unit = unit_match["unit"]
            pair = _PAIR.search(left)
            # "twenty-five" is a compound word number, not a reversed
            # twenty-to-five range. Require the tightly hyphenated spelling.
            if (
                pair
                and pair["sep"] == "-"
                and pair["first"] in _TENS
                and pair["last"] in _SMALL
                and 1 <= _SMALL[pair["last"]] <= 9
                and pair.group().strip() == f"{pair['first']}-{pair['last']}"
            ):
                pair = None
            if pair and pair["sep"] == "and":
                preceding = _PREFIX.search(left[: pair.start()])
                # "₹250 and 30 minutes" contains two independent roles.
                if not preceding or preceding["cue"] != "between":
                    if preceding and preceding["cue"] == "within":
                        # "within 30 and 40 minutes" can be a range or two
                        # independent roles. Ask instead of inventing a price.
                        raise ValueError(_DURATION_FAULT)
                    pair = None
            match = pair or _SINGLE.search(left)
            suffix = _SUFFIX.match(s, unit_match.end())
            if not match:
                # "min ₹180" is a monetary minimum, not a time clause.
                if unit == "min" and re.match(
                    r"\s*(?:₹|[+-]?\d|rs\b|inr\b)", s[unit_match.end() :]
                ):
                    continue
                if (
                    _TIME_CONTEXT.search(left)
                    or _UNSUPPORTED_WORD.search(left)
                    or suffix
                ):
                    raise ValueError(_DURATION_FAULT)
                continue
            start = match.start()
            before_amount = left[:start]
            if _CURRENCY_BEFORE.search(before_amount):
                raise ValueError(_CURRENCY_DURATION_FAULT)
            if (
                not pair
                and re.search(r"\b(?:half|quarter)\b", match["amount"])
                and _COMPOUND_BEFORE.search(before_amount)
            ):
                raise ValueError(_DURATION_FAULT)
            prefix = _PREFIX.search(before_amount)
            cue = prefix["cue"] if prefix else ""
            if prefix:
                start = prefix.start()
            if unit == "m" and re.match(
                r"\s+(?:long|wide|tall|deep|away|distance|near|of|from(?!\s+now\b))\b",
                s[unit_match.end() :],
            ):
                raise ValueError(_DURATION_FAULT)
            if unit in _COMPACT_UNITS and not (
                cue in _COMPACT_TIME_CUES
                or (
                    suffix
                    and re.search(
                        r"\b(?:mein|me|mai|ke|se|tak)\b|में|के|से|तक", suffix["cue"]
                    )
                )
                or re.search(
                    r"\b(?:eta|delivery|deliver(?:ed|s)?|arrive(?:s|d)?)\b",
                    s[max(0, start - 36) : start],
                )
            ):
                # "30 m" by itself, or a recipe length, is ambiguous;
                # neither a price nor an ETA is inferred from it. A clear
                # "within 30m"/"5m mein" can bind the delivery duration.
                raise ValueError(_DURATION_FAULT)
            if cue in _UNSUPPORTED_PREFIX:
                raise ValueError(_DURATION_FAULT)
            if pair:
                low, value = _amount(match["first"]), _amount(match["last"])
                if low > value or cue in _STRICT_PREFIX:
                    raise ValueError(_DURATION_FAULT)
            else:
                if cue in ("between", "from"):
                    # A missing endpoint or a misleading "from 30 minutes"
                    # does not establish a valid time range.
                    raise ValueError(_DURATION_FAULT)
                value = _amount(match["amount"])
            strict = cue in _STRICT_PREFIX
            end = unit_match.end()
            if suffix:
                qualifier = suffix["cue"]
                if re.match(r"^(?:or|ya|या)\b", qualifier) and re.match(
                    r"\s*(?:₹|[+-]?\d|rs\b|inr\b)", s[suffix.end() :]
                ):
                    # "30 minutes or under ₹250" is a cross-role disjunction,
                    # not an ETA suffix that can erase a price comparator.
                    raise ValueError(_DURATION_FAULT)
                base = _NEGATED_SUFFIX.sub("", qualifier)
                negated = base != qualifier
                if (
                    (_LATER_SUFFIX.fullmatch(base) and not negated)
                    or (_STRICT_SUFFIX.fullmatch(base) and negated)
                    or qualifier in _UNSUPPORTED_SUFFIX
                ):
                    raise ValueError(_DURATION_FAULT)
                strict = strict or bool(_STRICT_SUFFIX.fullmatch(base) and not negated)
                end = suffix.end()
            # Adjacent different units could be a compound duration, not
            # independent ceilings. Do not truncate "1 hour 30 minutes" to 30.
            factor = _factor(unit)
            if spans:
                bridge = s[spans[-1][1] : start].strip(" ,")
                if start < spans[-1][1] or re.fullmatch(r"(?:or|ya|या)", bridge):
                    raise ValueError(_DURATION_FAULT)
                if (
                    not cue
                    and not bridge
                    or (
                        not cue
                        and previous_factor != factor
                        and bridge in ("and", "aur", "और")
                    )
                ):
                    raise ValueError(_DURATION_FAULT)
            minutes = value / Decimal(60) if factor < 1 else value * factor
            if minutes > _MAX_MINUTES:
                raise ValueError(_DURATION_FAULT)
            limit = int(
                minutes.to_integral_value(
                    rounding=ROUND_CEILING if strict else ROUND_FLOOR
                )
            ) - int(strict)
            limits.append(max(0, limit))
            spans.append((start, end))
            previous_factor = factor
        if not spans and _UNSUPPORTED_WITHOUT_UNIT.search(s):
            raise ValueError(_DURATION_FAULT)
    except ValueError as problem:
        return DurationParse(s, spans=tuple(spans), error=str(problem))
    return DurationParse(s, min(limits) if limits else None, tuple(spans))
