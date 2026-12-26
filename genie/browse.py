"""Bounded, read-only search context; not an approval or a cart rule."""

import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from .intent import Intent, parse


class BrowseFrame(BaseModel):
    query: str = Field("", max_length=90)
    cuisine: str = Field("", max_length=40)
    restaurant: str = Field("", max_length=80)
    spend: int | None = Field(None, ge=0)
    quantity: int = Field(1, ge=1, le=100)
    spice: Literal["mild", "spicy", "any"] = "any"
    language: Literal["en", "hi"] = "en"
    lowest_total: int | None = Field(None, ge=0)

    @classmethod
    def load(cls, raw):
        if raw is None:
            return None
        try:
            return cls.model_validate(raw)
        except ValidationError:
            return None

    @classmethod
    def from_intent(cls, intent, options=()):
        fields = intent.model_dump(
            include={
                "query",
                "cuisine",
                "restaurant",
                "spend",
                "quantity",
                "spice",
                "language",
            }
        )
        return cls(
            **fields,
            lowest_total=min(
                (dish["price"] * intent.quantity for dish in options), default=None
            ),
        )

    def as_intent(self):
        return Intent(**self.model_dump(exclude={"lowest_total"}))


# Match an entire filter-only turn, rather than selecting arbitrary words
# from it. A new named dish or restaurant, negated topic or cart action cannot
# accidentally inherit an old search. A model cannot extend this grammar.
_MONEY = (
    r"(?:under|below|less than|within|up to|upto|at most|maximum|max|budget(?: of)?)"
    r"\s*(?:rs\.?|inr)?\s*\d+(?:\s*rupees?)?"
    r"|\d+\s*(?:ke andar|se kam|se niche|se neeche|tak|max|budget|or less|or under|or below)"
)
_TIME = (
    r"(?:(?:under|below|less than|within|in|at most|up to)\s+)?\d+\s*(?:mins?|minutes?)"
)
_SPICE = r"(?:mild|less spicy|not too spicy|spicy|not spicy|kam teekha|teekha|tikha|any spice)"
_DIET = r"(?:vegetarian|veg|jain|eggetarian|non[ -]?veg(?:etarian)?|nonveg|shakahari)(?: only)?"
_ALLERGEN = r"(?:peanuts?|groundnuts?|tree[ -]?nuts?|nuts?|dairy|milk|gluten|wheat|eggs?|shellfish|soya?)"
_AVOID = rf"(?:(?:without|with no|no|avoid)\s+{_ALLERGEN}(?:\s*(?:,|and)\s*{_ALLERGEN})*|{_ALLERGEN}(?:[- ]free|\s+(?:bilkul\s+)?(?:nahi|nahin)))"
_CHEAP = r"(?:(?:a bit|slightly)\s+)?(?:cheaper(?: ones?| options?)?|less expensive|more affordable(?: options?)?|sasta(?: wala)?)"
_FILTER = rf"(?:{_TIME}|{_MONEY}|{_SPICE}|{_DIET}|{_AVOID}|{_CHEAP})"
_FILLER = r"(?:(?:(?:what|how) about|what if|and|but|instead|actually|same(?: as before| options?| ones?| restaurant| dish)?|please|aur|ab)\s+)*"
_ASK = (
    r"(?:(?:can|could|would) (?:we|you|i) (?:show|find|suggest|see|get)"
    r"(?: (?:me|us|it|these|those|something))?(?: (?:something|anything|a|the))?|"
    r"(?:get me|order|add)(?: (?:something|anything|a|the|it|this|that))?|"
    r"show(?: me)?|find(?: me)?|suggest(?: me)?|do you have|anything|something|any|some|options?)"
)
_FILTER_TURN = re.compile(
    rf"^{_FILLER}(?:{_ASK}\s+(?:(?:some|any|more|other|the same)\s+)?(?:options?\s+)?)?"
    rf"{_FILTER}(?:(?:\s*(?:,|and|but|aur)\s*|\s+){_FILTER})*"
    r"(?:\s+(?:please|chahiye|wala|mein|now|instead|only))?$"
)
_AMBIGUOUS = re.compile(
    r"^(?:(?:what|how) about(?: \d+(?: instead|now)?)?|anything else|something else|"
    r"same(?: as before)?|(?:(?:any|some) )?(?:more|other) (?:ones?|options?)|"
    r"aur kuch|what about that)(?: please)?$"
)
_DEICTIC = re.compile(
    r"^(?:what about|how about|what if|same|and\b|but\b|aur\b|ab\b|instead\b|"
    r"(?:no|nahi|nahin)\s*,|(?:can|could|would) (?:we|you|i) (?:see|find|get) (?:it|these|those)\b)"
)


def _normalise(text):
    # The pre-existing parser already understands these Roman Hindi suffixes.
    for source, target in (
        ("के अंदर", "ke andar"),
        ("से कम", "se kam"),
        ("से नीचे", "se neeche"),
        ("तक", "tak"),
    ):
        text = text.replace(source, target)
    return re.sub(r"\binr\b", "rs", text, flags=re.IGNORECASE)


def refinement_kind(text):
    # Decimal commas are handled like parse(); only a bounded full-turn
    # grammar is inherited, never raw transcript history.
    subject = re.sub(r"(?<=\d),(?=\d{3}\b)", "", _normalise(text)).replace("₹", "")
    subject = " ".join(subject.casefold().strip(" .!?,").split())
    # "No, under 160" rejects the previous suggestions, not a cart
    # preview. Only strip a discourse marker, not "no dairy".
    subject = re.sub(r"^(?:no|nahi|nahin)\s*,\s*", "", subject)
    subject = re.sub(
        r"^(?:no|nahi|nahin)\s+(?=under\b|below\b|within\b|less than\b|up to\b|at most\b)",
        "",
        subject,
    )
    if _FILTER_TURN.fullmatch(subject):
        return "cheaper" if re.search(rf"(?<!\w){_CHEAP}(?!\w)", subject) else "filter"
    if _AMBIGUOUS.fullmatch(subject):
        return "ambiguous"
    return None


def requires_context(text, kind):
    return kind in ("cheaper", "ambiguous") or bool(
        _DEICTIC.match(text.casefold().strip())
    )


def ambiguous_cart_reference(text):
    # Exact code/ordinal/add-it choices are routed separately. Here the
    # customer has used a write-like command but not identified a target.
    return bool(
        re.search(
            r"^(?:(?:please|actually|now)\s+)*(?:(?:can|could|would) you\s+)?"
            r"(?:get me|order|add|i want(?: to (?:order|add))?)\s+"
            r"(?:(?:a|an|the)\s+)*(?:something|anything|it|this|that|one|"
            r"cheaper|same|some|more)\b",
            text.casefold().strip(),
        )
    )


def has_explicit_topic(text, intent):
    """An unsupported follow-up may start a new search only with a new subject.

    The deterministic parser recognises common dishes/categories and exact
    venues. Other model-supplied topics must occur in the current utterance;
    a hallucinated subject cannot replace the previous browse frame.
    """
    literal = parse(text, Intent())
    if literal.query or literal.cuisine or literal.restaurant:
        return True
    subject = text.casefold()
    return any(
        value.strip() and value.casefold().strip() in subject
        for value in (intent.query, intent.cuisine, intent.restaurant)
    )


def refine(frame, text, kind):
    """Return the resolved browse intent; None means ask a focused question."""
    if kind == "ambiguous":
        return None
    subject = (
        re.sub(r"(?<=\d),(?=\d{3}\b)", "", _normalise(text)).replace("₹", "").casefold()
    )
    changes = parse(subject, Intent())
    prices, times = [], []
    for match in re.finditer(
        rf"(?<!\w)(?:(?P<eta>{_TIME})|(?P<money>{_MONEY}))(?!\w)", subject
    ):
        parsed = parse(match.group(), Intent())
        if match["money"] is not None and parsed.spend is not None:
            prices.append(parsed.spend)
        if match["eta"] is not None and parsed.minutes is not None:
            times.append(parsed.minutes)
    if prices:
        changes.spend = min(prices)
    if times:
        changes.minutes = min(times)
    intent = frame.as_intent()
    if kind == "cheaper":
        if frame.lowest_total is None:
            return None
        cap = max(0, frame.lowest_total - 1)
        caps = [
            value for value in (cap, frame.spend, changes.spend) if value is not None
        ]
        intent.spend = min(caps)
    elif changes.spend is not None:
        # A customer's new browse cap replaces the previous browse cap.
        # Cart rules are combined independently and can only tighten.
        intent.spend = changes.spend
    # A price-only phrase unsupported by the original parser must
    # clarify rather than rerun with a silently unchanged limit.
    elif re.search(r"\d", text) and changes.minutes is None:
        return None
    intent.diet = changes.diet
    intent.minutes = changes.minutes
    intent.allergens = changes.allergens
    if changes.spice != "any":
        intent.spice = changes.spice
    elif re.search(r"\bany spice\b", text.casefold()):
        intent.spice = "any"
    if changes.language == "hi" or re.search(
        r"\b(?:se kam|ke andar|tak|aur|sasta)\b|[\u0900-\u097f]", text.casefold()
    ):
        intent.language = "hi"
    else:
        intent.language = "en"
    intent.mode = "search"
    return intent
