"""Bounded, read-only search context; not an approval or a cart rule."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from . import db as d
from .browse_ranking import (
    RatingSubject,
    cheapest_patch,
    cheapest_topic_residue,
    rating_patch,
    rating_question,
)
from .duration import parse_duration
from .history import HistoryGroundingError, history_query, venue_is_excluded
from .intent import Intent, parse, requested_action
from .money import (
    MoneyRange,
    additional_browse,
    merge_money,
    parse_browse_quantity,
    parse_money,
)
from .read_topics import (
    explicit_generic,
    explicit_type_generic,
    indic_dish_subject,
    jain_generic,
    requested_dish_type,
    semantic_read_topic,
)


class BrowseTask(BaseModel):
    """Mutable read task slots with bounded provenance; not action authority."""

    # Keep legacy frame fields/deserialization for existing conversation rows.
    query: str = Field("", max_length=90)
    topic_status: Literal["resolved", "unavailable", "unresolved"] = "resolved"
    cuisine: str = Field("", max_length=40)
    restaurant: str = Field("", max_length=80)
    spend: int | None = Field(None, ge=0)
    money: MoneyRange | None = None
    add_on: bool = False
    quantity: int = Field(1, ge=1, le=100)
    spice: Literal["mild", "spicy", "any"] = "any"
    language: Literal["en", "hi"] = "en"
    lowest_total: int | None = Field(None, ge=0)
    minutes: int | None = Field(None, ge=0)
    min_spice: int | None = Field(None, ge=0, le=5)
    max_spice: int | None = Field(None, ge=0, le=5)
    min_dish_rating: float | None = Field(None, ge=0, le=5)
    min_restaurant_rating: float | None = Field(None, ge=0, le=5)
    rating_pending: RatingSubject | None = None
    exclude_cheapest: bool = False
    excluded_cheapest_price: int | None = Field(None, ge=0)
    diet: Literal["veg", "nonveg", "eggetarian", "jain"] | None = None
    dish_type: Literal["veg", "egg", "nonveg"] | None = None
    city: str | None = Field(None, max_length=60)
    restaurant_id: str | None = Field(None, max_length=12)
    excluded_restaurant: str | None = Field(None, max_length=80)
    excluded_dish: str | None = Field(None, max_length=90)
    history_mode: Literal["usual", "last", "untried", "favorite"] | None = None
    exclude_last: bool = False
    venues: list[str] = Field(default_factory=list, max_length=3)
    provenance: dict[
        Literal["query", "cuisine", "restaurant", "spend", "money", "add_on", "quantity", "spice", "min_spice", "max_spice", "min_dish_rating", "min_restaurant_rating", "rating_pending", "exclude_cheapest", "minutes", "diet", "dish_type", "city", "history_mode", "exclude_last", "excluded_restaurant", "excluded_dish"],
        Literal["explicit", "inherited"],
    ] = Field(default_factory=dict, max_length=23)

    @model_validator(mode="after")
    def legacy_spice_bounds(self):
        # Older checkpoints only stored coarse spice. Preserve their actual
        # read constraint when moving to exact numeric task slots.
        if self.min_spice is None and self.max_spice is None:
            if self.spice == "spicy":
                self.min_spice = 4
            elif self.spice == "mild":
                self.max_spice = 2
        return self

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
                "money",
                "quantity",
                "spice",
                "language",
                "minutes",
                "diet",
            }
        )
        return cls(
            **fields,
            lowest_total=min(
                (dish["price"] * intent.quantity for dish in options), default=None
            ),
            venues=list(dict.fromkeys(option.get("restaurant", "") for option in options if option.get("restaurant")))[:3],
        )

    def as_intent(self):
        data = self.model_dump(include={"query", "cuisine", "restaurant", "spend", "quantity", "spice", "language", "minutes", "diet"})
        # A strict impossible ETA of 0 is a valid empty browse task, but
        # Intent's original schema takes positive integer ETA.
        if data.get("minutes") == 0:
            data["minutes"] = None
        data["money"] = self.money
        return Intent(**data)

    def model_context(self):
        # Explicit read-only user topic and filters, not history, saved
        # profile, private allergies/health, selection tokens or result IDs.
        context = self.model_dump(include={"query", "cuisine", "restaurant", "spend", "money", "quantity", "spice", "language", "minutes", "min_spice", "max_spice", "min_dish_rating", "min_restaurant_rating", "exclude_cheapest"})
        # Keep an unresolved explicit venue locally for clarification rather
        # than replaying arbitrary free text (or an accidental address) to
        # the model across turns.
        if self.restaurant and not any(r["name"].casefold() == self.restaurant.casefold() for r in d.REST.values()):
            context["restaurant"] = ""
        return context

    def with_results(self, rows):
        return self.model_copy(update={
            "lowest_total": min((dish["price"] * self.quantity for dish in rows), default=None),
            "venues": list(dict.fromkeys(x.get("restaurant", "") for x in rows if x.get("restaurant")))[:3],
        })


# Keep the earlier frame name for 2B/3A persisted contracts and old checkpoints.
BrowseFrame = BrowseTask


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


_GREETING = re.compile(
    r"(?:hi|hello|hey|namaste|namaskar|नमस्ते|नमस्कार|हाय|हेलो|"
    r"good (?:morning|afternoon|evening)|शुभ प्रभात|सुप्रभात)(?:\s+(?:genie|there|ji|जी))?"
)
_WELLBEING = re.compile(
    r"(?:(?:aaj|आज)\s+)?"
    r"(?:how (?:are you(?: doing)?|is it going|are things|do you do)|how's (?:it going|everything)|"
    r"(?:kaise|kaisi) (?:ho|hain|hai|he)|kya haal (?:hai|hain)|"
    r"(?:aap|tum)(?: aaj)? (?:kaise|kaisi) (?:ho|hain|hai)|"
    r"(?:(?:आप|तुम) (?:आज )?)?कैसे (?:हैं|हो|है)|क्या हाल है)"
    r"(?:\s+(?:today|this (?:morning|afternoon|evening)|aaj|आज))?(?:\s+(?:genie|ji|जी))?"
)
_ACK = re.compile(
    r"^(?:thank(?:s| you)(?: so much)?|great|nice|cool|good|sounds good|alright|"
    r"ok(?:ay)?|badhiya(?: hai)?|achha|acha|theek hai|thik hai|ठीक है|बहुत बढ़िया|बढ़िया|धन्यवाद|"
    r"(?:bahut|bohot|bohut) badhiya(?: shukriya)?|shukriya|शुक्रिया)"
    r"(?:\s+(?:thanks|please))?$"
)
_ACK_HESITATION = re.compile(
    r"^(?:h+m+|mm-hmm|uh-huh)(?:(?:\s*[,!.]\s*|\s+)(?:ok(?:ay)?|thanks?))?$"
)
def social_response(text):
    """Recognize only complete non-mutating social turns; never drop a clause.

    This local path needs neither a model call nor a catalogue search. A
    leading greeting in a substantive request remains a substantive request.
    """
    raw = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    full = " ".join(re.sub(r"[,.!?।]+", " ", raw).split())
    hindi = bool(re.search(r"[\u0900-\u097f]", full))
    roman = bool(re.search(r"\b(?:namaste|namaskar|kaise|kaisi|haal|badhiya|achha|acha|theek|thik|shukriya)\b", full))
    greeting = _GREETING.match(full)
    remaining = full[greeting.end():].strip() if greeting else full
    if _WELLBEING.fullmatch(remaining):
        if hindi:
            return "मैं ठीक हूँ, धन्यवाद! आपका दिन कैसा जा रहा है?"
        if roman:
            return "Main bilkul theek hoon, shukriya! Aap kaise hain?"
        return "I'm doing well, thanks for asking! How are you?"
    if _GREETING.fullmatch(full):
        if hindi:
            return "नमस्ते! आज आप क्या खाना चाहेंगे?"
        if roman:
            return "Namaste! Aaj aap kya khana chahenge?"
        return "Hi! What would you like to eat?"
    if _ACK.fullmatch(full) or _ACK_HESITATION.fullmatch(raw.strip(" .!?,")):
        if hindi:
            return "ज़रूर! अगर कुछ बदलना हो तो बताइए।"
        if roman:
            return "Zaroor! Kuch badalna ho toh batayiye."
        return "You're welcome. Let me know if you'd like to change the options."
    return None


_REFERENTIAL_PRICE_PATCH = re.compile(
    r"^(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?"
    r"(?:raise|lower|increase|decrease|change|adjust)\s+(?:it|that)\s+to$"
)
_UNSUPPORTED_RELATIVE_PRICE = re.compile(
    r"^(?:(?:something|anything|one|an?\s+option)\s+)?"
    r"(?:(?:a little|a bit|slightly)\s+)?more expensive"
    r"(?:\s+than\s+(?:the\s+(?:first|second|third|last|previous)\s+one|that|it|those|these))?$"
)
_ACK_PREFIX = re.compile(
    r"^(?:badhiya(?: hai)?|achha|acha|theek hai|thik hai|ठीक है|बढ़िया|great|nice|okay|ok|thanks)"
    r"(?:[,!.]\s*|\s+(?=(?:ab|aur|kya|under|within|below|what|how|can|show|try|\d|₹)\b))"
)
_CHEAPER_CONTEXT = re.compile(
    r"\b(?:cheap(?:er|er ones?|er options?)|less expensive|more affordable|"
    r"(?:thoda|thodi|isse|is se|aur)\s+sast[aei]|sast[aei]\s+(?:batao|dikhana|hai))\b"
    r"|थोड़ा सस्ता|इससे सस्ता"
)
_FRESH_GENERIC_READ = re.compile(
    r"^(?:(?:please|now)\s+)?(?:show|find|suggest|recommend|list)\s+"
    r"(?:(?:me|us)\s+)?(?:(?:some|any|available)\s+)?(?:food|dishes|items|meal options|dinner|lunch|breakfast|something to eat)"
    r"(?:\s+please)?[.!?]*$"
)
_CONTEXT_MARKER = re.compile(
    r"\b(?:same|these|those|they|there|ones|instead|what about|how about|what if|"
    r"only the|just the|aur|ab|different restaurant|another restaurant|cheaper|more affordable)\b"
)
_VENUE_REFERENCE = re.compile(
    r"\b(?:same restaurant|same place|same venue|do they have|at this place|from there|"
    r"usi restaurant|usi jagah)\b|उसी रेस्टोरेंट|उसी जगह"
)
# Explicit generic availability at a prior venue starts a broad topic at
# that venue, retaining existing price/diet/ETA/exclusion filters. Never
# interpret a bare deictic reference as a fresh unbounded search.
_SAME_VENUE_GENERAL = re.compile(
    r"(?:(?:same restaurant|same place|same venue|usi restaurant|usi jagah)\s+(?:se|mein|me)"
    r"\s+(?:aur kya (?:available(?: hai)?|hai)|kya aur available(?: hai)?))"
    r"|(?:what else is available|what else do they have)(?:\s+(?:at|from)\s+"
    r"(?:the )?(?:same restaurant|same place|same venue|there))?"
    r"|(?:उसी रेस्टोरेंट|उसी जगह)\s+(?:से|में)\s+और क्या (?:मिलता है|उपलब्ध है|है)"
)
_DIFFERENT_VENUE = re.compile(r"\b(?:different|another|other)\s+(?:restaurant|venue|place)\b")
_ANY_VENUE = re.compile(r"\b(?:any|any other)\s+(?:restaurant|venue|place)\b")
_EXCLUDE_LAST = re.compile(r"\b(?:not|except|excluding|without|skip)\s+(?:(?:my|the)\s+)?(?:last|most recent)\s+(?:item|dish|meal|order)\b")
_INCLUDE_LAST = re.compile(r"\binclude\s+(?:(?:my|the)\s+)?(?:last|most recent)\s+(?:item|dish|meal|order)\b")
_NEGATED_USUAL = re.compile(
    r"\b(?:(?:do not|don't|dont)\s+(?:want|feel like|fancy)|not|no|anything but|anything other than|something other than)\s+(?:my|the)\s+usual\b"
)
_HISTORY = (
    ("untried", re.compile(r"\b(?:unusual|(?:haven't|have not|never) (?:tried|ordered))\b")),
    ("last", re.compile(r"\b(?:last (?:order|time|item)|same as my last)\b")),
    ("usual", re.compile(r"\b(?:my usual|usual order|usual from|what i usually)\b")),
    ("favorite", re.compile(r"\b(?:my favou?rite|what is my favou?rite)\b")),
)
_VENUE_STOP = re.compile(
    r"\b(?:under|above|over|below|within|less than|more than|up to|at most|at least|"
    r"with|without|in|before|by|and|but|please|near|ke andar|se kam|se neeche|"
    r"serves?|arrives?|order|add|which|no|only)\b|₹"
)
_VENUE_INTRO = re.compile(r"\b(?:(?P<negative>not|except|avoid|excluding)\s+(?:from|at)|from|at)\s+")
_VENUE_ACTION_OR_FOOD = re.compile(
    r"^(?:there|that|this|them|somewhere|anywhere|scratch|peanuts?|nuts?|dairy|milk|eggs?|gluten|wheat|"
    r"soy|sesame|shellfish|cashews?|garlic|onion|budget|remaining|leftover|least|most)\b"
)
_CITY_CONTEXT = re.compile(r"\b(?:in|near|around|city(?: of)?|delivery to)\s+")
_SPICE_PATTERN = re.compile(
    r"\bspice(?:\s+level)?\s*(?P<comparison>at least|at most|under|below|over|above|exactly|>=|<=|>|<)?\s*(?P<value>\d+)\b"
)
_NEGATIVE_DISH_PREFIX = re.compile(
    r"\b(?:don't|do not|didn't|did not|never)\s+(?:want|ask for|add|order|get|need)\s+"
    r"|^(?:no|not|without|except|excluding)\s+|\b(?:not|except|excluding)\s+(?!from\b|at\b|too\b|the last\b|my last\b)"
)
_NEGATIVE_DISH_HI = re.compile(
    r"^(.+?)\s+(?:nahi|nahin|mat|नहीं|नही|मत)"
    r"(?:\s+(?:chahiye|add|order|karo|karna|चाहिए|करो|करना)(?=$|\s)|\s*$)"
)


def surface(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return " ".join(re.findall(r"[\w\u0900-\u097f]+", text))


def topic_text(text):
    # Discourse markers are not semantic filters. Only strip well-bounded
    # leading acknowledgements, never meaningful ingredient/price words.
    text = " ".join(_normalise(unicodedata.normalize("NFKC", text)).casefold().strip().split())
    while True:
        stripped = _ACK_PREFIX.sub("", text, count=1).strip(" ,.!?")
        if stripped == text or not stripped:
            break
        text = stripped
    return text


def _trim_validated_read_connectors(subject, original, *, rating=False, delivery=False):
    """Remove only orphan grammatical connectors left by typed read masks.

    An authored trailing conjunction is incomplete text, not a filter mask.
    Keep it. Actual topic/ingredient words are never removed here.
    """
    if not (rating or delivery) or re.search(r"\b(?:with|and)\s*[,.;!?]*$", original):
        return subject
    # "with [rating] and [ETA]" leaves "with and"; each role was independently
    # validated. A lone ETA clause may leave an "and" but not an authored with.
    allowed = r"(?:with|and)" if rating else "and"
    return re.sub(rf"(?:\b{allowed}\b[\s,.;!?]*)+$", "", subject).strip()


@dataclass
class VenuePatch:
    name: str | None = None
    restaurant_id: str | None = None
    excluded: str | None = None
    subject: str = ""
    ambiguous: bool = False


def venue_patch(text, original=None):
    # Prefer exact published catalogue name/id, including punctuation,
    # then retain a bounded explicit unresolved name instead of dropping it.
    subject = text
    normalized = surface(text)
    venues = []
    for rid, restaurant in d.REST.items():
        name = restaurant["name"]
        norm_name = surface(name)
        if re.search(r"(?<!\w)" + re.escape(norm_name) + r"(?!\w)", normalized):
            venues.append((len(norm_name), name, rid))
        elif re.search(r"\b" + re.escape(rid.casefold()) + r"\b", normalized):
            venues.append((len(rid), name, rid))
    if len(venues) > 1:
        return VenuePatch(subject=subject, ambiguous=True)
    if venues:
        _, name, rid = max(venues)
        name_pattern = r"[\W_]+".join(re.escape(token) for token in surface(name).split())
        pattern = r"(?<!\w)(?:" + name_pattern + "|" + re.escape(rid.casefold()) + r")(?!\w)"
        match = re.search(pattern, text.casefold())
        negative = bool(match and venue_is_excluded(text.casefold(), *match.span()))
        subject = re.sub(pattern, " ", text, flags=re.IGNORECASE)
        return VenuePatch(excluded=rid if negative else None, name=None if negative else name,
                          restaurant_id=None if negative else rid, subject=subject)
    for match in _VENUE_INTRO.finditer(text.casefold()):
        target = _VENUE_STOP.split(text[match.end():], maxsplit=1)[0].strip(" ,.!?")
        # "under", "at most", ingredient qualifiers, and anaphora are not venue names.
        if not target or _VENUE_ACTION_OR_FOOD.match(target) or len(target) > 80:
            continue
        # Keep requested unrecognized names verbatim enough to clarify.
        display_name = target
        if original:
            preserved = re.search(re.escape(target), unicodedata.normalize("NFKC", original).replace("’", "'"), re.IGNORECASE)
            if preserved:
                display_name = preserved.group()
        return VenuePatch(name=display_name, subject=text[:match.start()] + " " + text[match.end() + len(target):])
    return VenuePatch(subject=subject)


def read_topic_subject(text):
    """Drop explicitly rejected dish clauses, not affirmative topic words."""
    clauses = re.split(
        r"[;.!?,]+|\b(?:but|however|lekin|magar|just)\b|\band\s+(?=(?:not|no|don't|do not)\b)", text
    )
    rejected = None
    positive = []
    for clause in clauses:
        clause = clause.strip()
        negation = _NEGATIVE_DISH_PREFIX.search(clause)
        hindi = _NEGATIVE_DISH_HI.search(clause)
        if negation or hindi:
            # Refusing a cart mutation ("don't add dosa, just show options")
            # is not refusing the dish itself. Preserve the browse topic.
            if re.search(r"\b(?:don't|do not|didn't|did not|never)\s+(?:add|order|remove)\b", clause) and re.search(
                r"\b(?:show|find|suggest|list|options|browse|recommend)\b", text
            ):
                positive.append(clause)
                continue
            # Recognise only the target of the negation, not other positive
            # food earlier in the clause ("show dosa no peanuts").
            target = hindi[1] if hindi else clause[negation.end():]
            key = target.strip().upper()
            candidate = key if key in d.DISH else grounded_dish(target) or parse(target, Intent()).query
            if candidate:
                rejected = candidate
                if negation and negation.start():
                    prefix = clause[:negation.start()].strip()
                    # "I don't want biryani. Show any other food" leaves
                    # only an orphan speaker pronoun, not a positive topic.
                    if prefix not in {"i", "we", "please", "i just", "we just"}:
                        positive.append(prefix)
                continue
        positive.append(clause)
    return " ".join(positive), rejected


def explicit_excluded_alternative(text):
    """A literal rejected dish followed by an explicit generic read.

    This is not action authority. The negative-action guard may continue
    into read-only discovery only after resolving a positive browse clause.
    """
    source = topic_text(text)
    price = parse_money(source)
    if price.error:
        return False
    positive, rejected = read_topic_subject(price.residue if price.money else source)
    return bool(rejected and explicit_generic(positive, excluded=True))


def grounded_dish(text):
    subject = surface(text)
    found = {}
    # Only pinned names/IDs, never catalogue descriptions.
    for name in {dish["name"] for dish in d.DISH.values()}:
        full = surface(name)
        base_name = re.sub(r"\s*\([^)]*\)\s*$", "", name)
        base = surface(base_name)
        for norm, value in ((full, name), (base, base_name)):
            if norm and norm not in found and re.search(r"(?<!\w)" + re.escape(norm) + r"(?!\w)", subject):
                found[norm] = value
    named = max(found.items(), default=("", ""), key=lambda row: (len(row[0]), row[0]))[1]
    indic, ambiguous, _ = indic_dish_subject(text)
    # Name aliases ground a rejected object as well as a positive search,
    # without trusting model translations. Semantic reconciliation still
    # detects multiple competing topics on the full subject.
    return named or (indic if not ambiguous and indic else "")


def _city(text):
    # Explicit supported cities only. The actual delivery profile remains
    # authoritative; the agent explains other-city requests instead of
    # simulating delivery elsewhere.
    normalized = surface(text)
    for city in d.CENTRES:
        variants = [surface(city)]
        if city == "Bengaluru":
            variants += ["bangalore", "बेंगलुरु", "बैंगलोर"]
        elif city == "Delhi":
            variants += ["दिल्ली", "new delhi"]
        elif city == "Mumbai":
            variants += ["मुंबई", "bombay"]
        for variant in variants:
            if re.search(r"(?<!\w)" + re.escape(variant) + r"(?!\w)", normalized):
                return city
    for match in _CITY_CONTEXT.finditer(normalized):
        tail = normalized[match.end():].split()
        # A phrase with an unsupported explicit place must not silently use
        # the profile city. Require city-like syntax, not time/budget words.
        if tail and not re.match(r"\d", tail[0]) and tail[0] not in {
            "my", "the", "our", "this", "that", "your", "it", "under", "less", "more", "budget",
            "cart", "time", "mind", "minutes", "a", "an", "some", "any", "addition", "there",
            "spicy", "mild", "veg", "vegetarian", "jain", "nonveg", "stock", "season", "english", "hindi", "order",
            "lunch", "dinner", "breakfast", "between", "both", "and",
        } and (match.group().startswith(("city", "delivery")) or len(tail) <= 2):
            return " ".join(tail[:3])[:60]
    return None


def _history(text):
    # Rejecting an appetite/preference is not the same as refusing a cart
    # mutation ("don't add my usual, show options"). Only the former requests
    # untried alternatives, never the history item explicitly rejected.
    if _NEGATED_USUAL.search(text):
        return "untried"
    if _EXCLUDE_LAST.search(text) or _INCLUDE_LAST.search(text):
        # "My usual, but not the last item" is usual-with-exclusion,
        # not a request to fetch the last order.
        return next((mode for mode, pattern in _HISTORY if mode != "last" and pattern.search(text)), None)
    return next((mode for mode, pattern in _HISTORY if pattern.search(text)), None)


def _belongs_to(query, cuisine):
    if not query or not cuisine:
        return False
    terms = surface(query).split()
    return any(
        all(term in surface(dish["name"]) for term in terms)
        and d.REST.get(dish["restaurant_id"], {}).get("cuisine", "").casefold() == cuisine.casefold()
        for dish in d.DISH.values()
    )


@dataclass
class BrowseResolution:
    intent: Intent
    task: BrowseTask | None
    kind: Literal["new", "refinement", "cheaper", "ambiguous", "ack", "action"]
    message: str = ""


def resolve_browse(frame, text, inferred=None):
    """Resolve persisted read context by explicit slots before model output.

    A model may propose a catalogue-grounded read topic only with positive
    subject evidence. For filter slots and action authority, explicit user
    wording remains authoritative.
    """
    source = topic_text(text)
    social = social_response(text)
    if social:
        return BrowseResolution(Intent(), frame, "ack", social)
    if frame and _UNSUPPORTED_RELATIVE_PRICE.fullmatch(source.strip(" .!?,")):
        return BrowseResolution(
            frame.as_intent(), frame, "ambiguous",
            "What exact price range should I use? I’ll keep your current dish and other filters.",
        )
    prior_rating = None
    if frame:
        if frame.min_dish_rating is not None and frame.min_restaurant_rating is not None:
            prior_rating = "unspecified"
        elif frame.min_restaurant_rating is not None:
            prior_rating = "restaurant"
        elif frame.min_dish_rating is not None:
            prior_rating = "dish"
    # A complete report of the *previous* no-match is not a second current
    # budget or subject. Only accept a separate explicitly general read
    # question; all other multi-clause requests keep their normal parser.
    echo = re.fullmatch(
        r"you said (?:no |there (?:is|are) no |you (?:could not|couldn't) find )[^.!?]+[.!?]\s+(.+)",
        source,
    )
    if echo:
        current = echo[1]
        current_rating = rating_patch(current, frame.rating_pending if frame else None, prior_rating)
        current_read = current_rating.residue
        current_price = parse_money(current_read)
        current_subject = current_price.residue if current_price.money and current_price.residue else current_read
        current_subject = cheapest_topic_residue(current_subject)
        current_duration = parse_duration(current_subject)
        if current_duration.spans and not current_duration.error:
            current_subject = current_duration.masked()
        current_subject = _trim_validated_read_connectors(
            current_subject, current, rating=current_rating.mentioned and not current_rating.error,
            delivery=bool(current_duration.spans and not current_duration.error),
        )
        if not current_price.error and explicit_generic(current_subject) and requested_action(current) == "search":
            source = current
    rating = rating_patch(source, frame.rating_pending if frame else None, prior_rating)
    read_source = rating.residue
    exclude_cheapest, ranking_error = cheapest_patch(source)
    price = parse_money(read_source)
    quantity = parse_browse_quantity(read_source)
    if frame and price.money and price.money_only and not (price.explicit_comparator or price.explicit_scope):
        return BrowseResolution(Intent(), frame, "ambiguous", "Do you mean under that amount, exactly that amount, or above it?")
    if price.error or quantity.error:
        return BrowseResolution(Intent(), frame, "ambiguous", price.error or quantity.error or "")
    literal = parse(read_source, Intent())
    parsed = parse(source, inferred.model_copy(deep=True) if inferred is not None else Intent())
    # Validated price clauses such as "from ₹180 to ₹250" are removed
    # before explicit venue recognition; the number is never a restaurant.
    topic_source = price.residue if price.money and price.residue else read_source
    # Exact comparator phrases are already typed. Do not misread them as
    # a new unknown food subject while retaining their ranking authority.
    if exclude_cheapest is not None or ranking_error:
        topic_source = cheapest_topic_residue(topic_source)
    # Validated delivery durations are also non-topic text. In particular
    # "from 30 to 40 minutes" is not a restaurant name or positive dish.
    topic_duration = parse_duration(topic_source)
    if topic_duration.spans and not topic_duration.error:
        topic_source = topic_duration.masked()
    # A validated rating span may leave only its "with" connector. It is
    # not a food subject and must not prevent an explicit general read
    # from retiring an old topic. Do not strip an incomplete real clause
    # when nothing was recognized as a valid rating.
    topic_source = _trim_validated_read_connectors(
        topic_source, source, rating=rating.mentioned and not rating.error,
        delivery=bool(topic_duration.spans and not topic_duration.error),
    )
    same_venue_general = bool(_SAME_VENUE_GENERAL.fullmatch(topic_source.strip(" ,.!?")))
    # An explicit "same restaurant" reference is not an unknown literal
    # restaurant name (e.g. "at the same restaurant"). Bind below.
    venue = VenuePatch(subject=topic_source) if same_venue_general else venue_patch(topic_source, original=text)
    if venue.ambiguous:
        return BrowseResolution(literal, frame, "ambiguous", "Which one restaurant should I look at?")
    positive_subject, excluded_dish = read_topic_subject(venue.subject)
    dish_type, type_ambiguous = requested_dish_type(source)
    if type_ambiguous:
        return BrowseResolution(literal, frame, "ambiguous", "Do you want non-vegetarian dishes specifically, or another dietary type?")
    generic_jain = jain_generic(positive_subject)
    positive = parse(positive_subject, Intent())
    explicit_query = grounded_dish(positive_subject) or positive.query
    # A venue name, rejected dish or city name is not a positive topic.
    explicit_cuisine = positive.cuisine
    explicit_city = _city(source)
    if same_venue_general:
        explicit_query, explicit_cuisine = "", ""
    history = _history(source)
    # Both paths must respect explicit history refusals before grounding.
    # Keep existing browse alias modes, but the owned-history resolver can
    # recognize additional phrasing and may fail closed on a contradiction.
    try:
        history_request = history_query(topic_source)
    except HistoryGroundingError as error:
        return BrowseResolution(literal, frame, "ambiguous", str(error))
    if history is None and history_request:
        history = history_request.mode
    exclude_last = True if _EXCLUDE_LAST.search(source) else False if _INCLUDE_LAST.search(source) else None
    reference = bool(_CONTEXT_MARKER.search(source) or _VENUE_REFERENCE.search(source))
    cheaper = bool(_CHEAPER_CONTEXT.search(source))
    different = bool(_DIFFERENT_VENUE.search(source))
    any_venue = bool(_ANY_VENUE.search(source))
    requested_qty = quantity.quantity if quantity.explicit else literal.quantity
    quantity_explicit = quantity.explicit
    explicit_eta = literal.minutes
    explicit_money = price.money
    explicit_add_on = additional_browse(source)
    explicit_spice = literal.spice != "any" or "any spice" in source
    explicit_diet = literal.diet is not None
    numeric_spice = None
    spice_match = _SPICE_PATTERN.search(source)
    if spice_match:
        value = int(spice_match["value"])
        if not 0 <= value <= 5:
            return BrowseResolution(literal, frame, "ambiguous", "Choose a spice level between 0 and 5.")
        comparator = spice_match["comparison"]
        if comparator in ("at least", ">=", "above", "over", ">"):
            lo, hi = value + (comparator in ("above", "over", ">")), 5
        elif comparator in ("at most", "<=", "under", "below", "<"):
            lo, hi = 0, value - (comparator in ("under", "below", "<"))
        else:
            lo = hi = value
        if lo > hi or not 0 <= lo <= hi <= 5:
            return BrowseResolution(literal, frame, "ambiguous", "That spice range has no possible level. Which level should I use?")
        if explicit_spice and (
            (literal.spice == "spicy" and hi < 4)
            or (literal.spice == "mild" and lo > 2)
        ):
            return BrowseResolution(literal, frame, "ambiguous", "Those spice preferences conflict. Which should I use?")
        numeric_spice = lo, hi
    elif re.search(r"\bspice level\b", source):
        return BrowseResolution(literal, frame, "ambiguous", "Choose an exact spice level from 0 to 5, or mild/spicy.")
    # Existing cart-action resolver owns explicit edits. Read-only quantity
    # phrases ("for two") and filter/deictic references are not edits.
    action = requested_action(source)
    if (generic_jain or dish_type) and action == "order" and not re.search(r"\b(?:add|order|get me)\b", source):
        action = "search"
    if dish_type and action != "search":
        return BrowseResolution(literal, frame, "ambiguous", "I can show matching non-vegetarian dishes; choose an exact menu item before changing the cart.")
    if action in ("order", "quantity", "swap", "remove") and (rating.mentioned or exclude_cheapest is not None or ranking_error):
        return BrowseResolution(literal, frame, "ambiguous", "I can show options using that rating or price preference. Choose the exact dish before changing your cart.")
    if action in ("quantity", "swap", "remove"):
        return BrowseResolution(parsed, None, "action")
    # Resolve a bounded positive subject independently from numeric/filter
    # slots. Explicit cart edits and owned-history requests retain their
    # existing deterministic resolver; the model cannot create either.
    semantic = None
    price_reference = bool(
        frame and frame.spend is not None and price.money and price.explicit_max and not price.explicit_min
        and _REFERENTIAL_PRICE_PATCH.fullmatch(surface(topic_source))
        and re.search(r"₹|\b(?:rs|inr|rupees?)\b", source)
    )
    if action not in ("quantity", "swap", "remove") and not history and not price_reference and not same_venue_general:
        # A venue's name has already been removed by venue_patch. Do the
        # same for a recognised city so it cannot be mistaken for food.
        semantic_subject = positive_subject
        if explicit_city and explicit_city in d.CENTRES:
            semantic_subject = re.sub(
                r"(?<!\w)" + re.escape(explicit_city) + r"(?!\w)", " ",
                semantic_subject, flags=re.IGNORECASE,
            )
        semantic = semantic_read_topic(
            semantic_subject, query=explicit_query, cuisine=explicit_cuisine,
            inferred=inferred, dishes=d.DISH, restaurants=d.REST,
            explicit_eta=explicit_eta is not None,
            explicit_add_on=explicit_add_on,
        )
    if semantic and semantic.status != "unresolved" and (semantic.query or semantic.cuisine):
        explicit_query, explicit_cuisine = semantic.query, semantic.cuisine
    generic_read = bool(
        same_venue_general
        or _FRESH_GENERIC_READ.fullmatch(topic_source.strip())
        or explicit_generic(topic_source)
        or explicit_generic(positive_subject, excluded=bool(excluded_dish))
        or (semantic and semantic.generic)
        or (dish_type is not None and not explicit_query and not explicit_cuisine and explicit_type_generic(positive_subject))
    )
    if generic_read:
        semantic = None
    # A fresh unknown topic must not inherit an unrelated old one. Store
    # only an unresolved typed marker, never arbitrary text from a model.
    unresolved = bool(semantic and semantic.status == "unresolved")
    has_current_topic = bool(explicit_query or explicit_cuisine or venue.name or history or generic_read or unresolved)
    if semantic and semantic.status in ("resolved", "unavailable") and action == "order" and not re.search(
        r"\b(?:add|order|get me)\b", source
    ):
        action = "search"
    # "30 min mein chahiye" refines the visible options. It doesn't select one.
    if (
        frame and explicit_eta is not None and not has_current_topic and action == "order"
        and re.search(r"\bchahiye\b", source)
        and not re.search(r"\b(?:order|add|get me)\b", source)
    ):
        action = "search"
    filter_patch = (
        explicit_eta is not None or explicit_money is not None or explicit_spice or explicit_diet or dish_type is not None
        or quantity_explicit or bool(explicit_city) or bool(literal.allergens)
        or numeric_spice is not None or rating.mentioned or exclude_cheapest is not None or bool(ranking_error) or exclude_last is not None
        or explicit_add_on
    )
    if action == "order" and (has_current_topic or not frame) and not cheaper and not (
        frame and reference and not explicit_query and not explicit_cuisine
    ):
        return BrowseResolution(parsed, None, "action")
    if action == "order" and not cheaper:
        return BrowseResolution(literal, frame, "ambiguous", "Which exact dish would you like? I won't change the cart from this reference.")
    same_query = bool(frame and explicit_query and surface(explicit_query) == surface(frame.query))
    same_cuisine = bool(frame and explicit_cuisine and explicit_cuisine.casefold() == frame.cuisine.casefold())
    subset = bool(frame and explicit_query and frame.cuisine and _belongs_to(explicit_query, frame.cuisine))
    venue_reference = bool(_VENUE_REFERENCE.search(source) or same_venue_general)
    if frame:
        # A new explicit independent dish or category begins a new task;
        # a venue/date/quantity/cap refinement retains the relevant slots.
        contextual = (
            not (explicit_query or explicit_cuisine or history)
            or same_query or same_cuisine or subset or venue_reference
            or (history is not None and history == frame.history_mode)
        )
    else:
        contextual = False
    if generic_read or unresolved:
        contextual = bool(frame and same_venue_general and not unresolved)
    if frame and explicit_add_on and not frame.add_on and not reference:
        contextual = False
    if not frame and (reference or cheaper or different or any_venue) and not has_current_topic:
        return BrowseResolution(literal, None, "ambiguous", "Which dish or cuisine should I look for, and with what filters?")
    if frame and not has_current_topic and not filter_patch and not (cheaper or different or any_venue or venue.excluded or excluded_dish):
        return BrowseResolution(literal, frame, "ambiguous", "What price or other filter should I change for these options?")
    if not has_current_topic and not filter_patch and not (frame and (cheaper or excluded_dish or venue.excluded or different)):
        # Retain model flexibility only for an actually grounded read term.
        # Otherwise its guessed topic is not evidence about user intent.
        return BrowseResolution(literal, frame, "ambiguous", "What cuisine or dish are you in the mood for?")
    task = frame.model_copy(deep=True) if contextual else BrowseTask()
    provenance = {key: "inherited" for key in task.provenance}
    changes = {}
    rejected_only = False
    if unresolved:
        changes.update(query="", cuisine="", topic_status="unresolved")
    elif explicit_query or explicit_cuisine or generic_read:
        changes["topic_status"] = semantic.status if semantic else "resolved"
    if explicit_query and not unresolved:
        changes["query"] = explicit_query
        if contextual and task.cuisine and not _belongs_to(explicit_query, task.cuisine):
            changes["cuisine"] = ""
    if explicit_cuisine and not unresolved:
        changes["cuisine"] = explicit_cuisine
        if not explicit_query and task.query and not _belongs_to(task.query, explicit_cuisine):
            changes["query"] = ""
    if venue.name:
        changes["restaurant"] = venue.name
        changes["restaurant_id"] = venue.restaurant_id
        changes["excluded_restaurant"] = None
    if venue.excluded:
        changes["excluded_restaurant"] = venue.excluded
        if task.restaurant_id == venue.excluded:
            changes["restaurant"] = ""
            changes["restaurant_id"] = None
    if different or any_venue:
        old_name = frame.restaurant if frame else ""
        old_id = frame.restaurant_id if frame else None
        if not old_name and frame and len(frame.venues) == 1:
            old_name = frame.venues[0]
            old_id = next((rid for rid, r in d.REST.items() if r["name"] == old_name), None)
        if different and not old_id:
            return BrowseResolution(literal, frame, "ambiguous", "Which restaurant should I avoid?")
        changes["restaurant"] = ""
        changes["restaurant_id"] = None
        changes["excluded_restaurant"] = old_id if different else None
    if venue_reference and not venue.name:
        old_name = frame.restaurant if frame else ""
        if not old_name and frame and len(frame.venues) == 1:
            old_name = frame.venues[0]
        if not old_name:
            return BrowseResolution(literal, frame, "ambiguous", "Which restaurant do you mean?")
        changes["restaurant"] = old_name
        changes["restaurant_id"] = next((rid for rid, r in d.REST.items() if r["name"] == old_name), None)
    if excluded_dish:
        changes["excluded_dish"] = excluded_dish
        if task.query and surface(task.query) == surface(excluded_dish) and not explicit_query and not generic_read:
            # The prior dish has been rejected, with no new positive subject.
            # Keep the unresolved task and merge *all current* typed filters
            # before asking. A later ETA/price-only turn cannot re-open the
            # rejected dish or silently use a stale, wider price ceiling.
            changes["query"] = ""
            changes["topic_status"] = "unresolved"
            rejected_only = True
    if explicit_city is not None:
        changes["city"] = explicit_city
    if same_venue_general:
        # Explicitly asks for other available foods, not the previous
        # history subset or dish. Keep policy/filter slots, including
        # excluded dish/restaurant, and re-resolve the exact prior venue.
        changes.update(query="", cuisine="", history_mode=None, exclude_last=False)
    elif history is not None:
        changes["history_mode"] = history
    if exclude_last is not None:
        changes["exclude_last"] = exclude_last
    previous_money = task.money or (MoneyRange(maximum=task.spend) if task.spend is not None else None)
    try:
        resolved_money = merge_money(previous_money, price)
    except ValueError:
        return BrowseResolution(literal, frame, "ambiguous", "The requested price bounds conflict. Which minimum or maximum should I change?")
    if resolved_money is not None:
        changes["money"] = resolved_money
        changes["spend"] = resolved_money.maximum if resolved_money.scope == "total" else None
    if explicit_add_on or (resolved_money and resolved_money.scope == "remaining"):
        changes["add_on"] = True
    if explicit_eta is not None:
        changes["minutes"] = max(0, explicit_eta)
    if explicit_spice:
        changes["spice"] = literal.spice
        changes["min_spice"] = 4 if literal.spice == "spicy" else None
        changes["max_spice"] = 2 if literal.spice == "mild" else None
    if numeric_spice is not None:
        changes["min_spice"], changes["max_spice"] = numeric_spice
        changes["spice"] = "any"
    if rating.mentioned:
        if rating.error:
            changes["rating_pending"] = rating.subject
        else:
            changes["min_restaurant_rating" if rating.subject == "restaurant" else "min_dish_rating"] = rating.minimum
            changes["rating_pending"] = None
    if exclude_cheapest is not None:
        changes["exclude_cheapest"] = exclude_cheapest
    if explicit_diet:
        changes["diet"] = literal.diet
        if dish_type is None:
            changes["dish_type"] = None
    if dish_type is not None:
        changes["dish_type"] = dish_type
    if quantity_explicit:
        changes["quantity"] = requested_qty
    if cheaper:
        if not frame or frame.lowest_total is None:
            return BrowseResolution(literal, frame, "ambiguous", "Which price should I aim below?")
        ceiling = max(0, frame.lowest_total - 1)
        if resolved_money and resolved_money.scope == "unit":
            ceiling //= frame.quantity
        try:
            resolved_money = MoneyRange(
                minimum=resolved_money.minimum if resolved_money else None,
                maximum=min(v for v in (ceiling, resolved_money.maximum if resolved_money else None) if v is not None),
                scope=resolved_money.scope if resolved_money else "total",
            )
        except ValueError:
            return BrowseResolution(literal, frame, "ambiguous", "A cheaper option would conflict with the minimum price. Which bound should change?")
        changes["money"] = resolved_money
        changes["spend"] = resolved_money.maximum if resolved_money.scope == "total" else None
    changes["language"] = "hi" if re.search(
        r"\b(?:badhiya|achha|acha|theek hai|thik hai|kya|sasta|se upar|se uper|ke under|aur|ab)\b|[\u0900-\u097f]",
        text.casefold(),
    ) else literal.language
    changes["lowest_total"] = None
    changes["excluded_cheapest_price"] = None
    changes["venues"] = []
    for key in changes:
        if key not in {"restaurant_id", "language", "lowest_total", "excluded_cheapest_price", "venues", "topic_status"}:
            provenance[key] = "inherited" if key in ("money", "spend") and not price.money and not cheaper and contextual else "explicit"
    changes["provenance"] = provenance
    task = BrowseTask.model_validate({**task.model_dump(), **changes})
    if task.topic_status == "unresolved":
        message = "Which dish would you like instead?" if rejected_only else "Which dish or cuisine do you mean? I won't substitute unrelated food."
        return BrowseResolution(literal, task, "ambiguous", message)
    ai = task.as_intent()
    if task.rating_pending:
        return BrowseResolution(ai, task, "ambiguous", rating.error or rating_question(task.rating_pending))
    if ranking_error:
        return BrowseResolution(ai, task, "ambiguous", ranking_error)
    # Current spoken ingredient declaration is processed by authoritative
    # policy before this resolver; never inject a model-invented restriction.
    ai.allergens = literal.allergens
    ai.mode = "search"
    return BrowseResolution(ai, task, "cheaper" if cheaper else "refinement" if contextual else "new")
