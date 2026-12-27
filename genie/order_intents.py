"""Ground order-status reads and explicit cancellation without food-search fallback.

The commerce tools still own actor authorization and cancellation eligibility.
Language recognition never grants authority to guess a different order. In
particular, a cancellation is an anchored command, not a prefix, and opaque
order IDs are preserved verbatim rather than case-folded.
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import select

from . import db as d
from .commerce import status

OrderOperation = Literal["track", "cancel", "cancel_help", "clarify", "decline"]
TargetKind = Literal["current", "latest", "id", "dish", "venue", "focus", "invalid"]
Language = Literal["en", "hinglish", "hi"]

# This is a reference *shape*, not proof of existence or ownership. Explicit
# malformed identifiers must still fail closed rather than act on the latest.
_ID = r"[A-Za-z0-9_-]{1,100}"
_OPAQUE = r"[A-Za-z0-9_-]{24}"
_ORDER = r"(?:\border(?:s|ing)?\b|ऑर्डर|आर्डर|आदेश)"
_CANCEL = r"(?:\bcancell?(?:ed|ing|ation)?\b|रद्द|कैंसल|कैंसिल|कैन्सल)"
_LATEST = r"(?:last|latest|most recent|आखिरी|अंतिम)"
_ID_SUFFIX = rf"(?:\s+(?:#{_ID}|(?:id|number)\s*[:#]?\s*{_ID}|{_OPAQUE}))?"
_POLITE = r"(?:(?:please|kindly|bhai)\s+)?"
_EN_CANCEL = re.compile(
    rf"{_POLITE}cancel\s+(?:(?:my|the|this|that)\s+)?"
    rf"(?:{_LATEST}\s+)?order{_ID_SUFFIX}(?:\s+please)?",
    re.IGNORECASE,
)
_HINGLISH_CANCEL = re.compile(
    rf"{_POLITE}(?:(?:mera|mere|meri|is|us)\s+)?(?:{_LATEST}\s+)?"
    rf"order{_ID_SUFFIX}(?:\s+ko)?\s+cancel\s+(?:kar\s*(?:do|dena|dijiye)|karo)(?:\s+please)?",
    re.IGNORECASE,
)
_HINDI_CANCEL = re.compile(
    rf"(?:(?:कृपया|प्लीज)\s+)?(?:(?:मेरा|मेरे|इस|उस)\s+)?"
    rf"(?:{_LATEST}\s+)?(?:ऑर्डर|आर्डर|आदेश){_ID_SUFFIX}(?:\s+को)?\s+"
    r"(?:रद्द|कैंसल|कैंसिल|कैन्सल)\s+(?:कर\s*(?:दो|दीजिए|दें|देना)|करो)",
    re.IGNORECASE,
)

# A complete second-person polite request is an owned receipt read only.
# Unlike the imperative patterns above, these phrases never grant cancellation
# authority. An explicit command for the selected receipt is a separate turn.
_EN_CANCEL_HELP = re.compile(
    rf"(?:(?:please|kindly)\s+)?(?:could|would|can)\s+you\s+"
    rf"(?:(?:please|kindly)\s+)?cancel\s+(?:(?:my|the|this|that)\s+)?"
    rf"(?:{_LATEST}\s+)?order{_ID_SUFFIX}(?:\s+please)?", re.IGNORECASE,
)
_HINGLISH_CANCEL_HELP = re.compile(
    rf"(?:kya\s+)?(?:aap|tum)\s+(?:(?:please|mera|mere|meri|is|us)\s+)?"
    rf"(?:{_LATEST}\s+)?order{_ID_SUFFIX}(?:\s+ko)?\s+"
    r"cancel\s+kar\s+sakt(?:e|i)\s+(?:hain?|ho)(?:\s+kya)?", re.IGNORECASE,
)
_HINDI_CANCEL_HELP = re.compile(
    rf"(?:क्या\s+)?(?:आप|तुम)\s+(?:(?:मेरा|मेरे|इस|उस)\s+)?"
    rf"(?:{_LATEST}\s+)?(?:ऑर्डर|आर्डर|आदेश){_ID_SUFFIX}(?:\s+को)?\s+"
    r"(?:रद्द|कैंसल|कैंसिल|कैन्सल)\s+कर\s+सकत(?:े|ी)\s+(?:हैं|है|हो)(?:\s+क्या)?",
    re.IGNORECASE,
)

# Status/ETA questions are separate from food discovery or historical meal
# preferences. A bare `order <dish>` remains the ordinary food action.
_STATUS_CUE = re.compile(
    r"\b(?:track(?:ing)?|status|where(?:'s|\s+is)|how\s+long|"
    r"on\s+(?:the|its)\s+way|when\s+will|"
    r"(?:has|is|was|been|got)\s+(?:it\s+|my\s+order\s+|the\s+order\s+)?"
    r"(?:not\s+)?(?:accepted|preparing|ready|delivered)|delivery\s+update|"
    r"kaha[n]?|kab|aayega|ayega|pahunchega|pahunch(?:a|ega)|ready\s+(?:nahi\s+)?hua)\b"
    r"|कहाँ|कहां|कब|स्थिति|स्टेटस|ट्रैक|तैयार|पहुँच|पहुंच|आएगा|आयेगा",
    re.IGNORECASE,
)
_FOOD_STATUS = re.compile(
    r"(?:where(?:'s|\s+is)\s+my\s+food|delivery\s+update(?:\s+please)?|"
    r"delivery\s+kab\s+tak\s+(?:aayegi|ayegi|aayega|ayega)|"
    r"mera\s+khana\s+kab\s+(?:aayega|ayega)|मेरा\s+खाना\s+कब\s+(?:आएगा|आयेगा))",
    re.IGNORECASE,
)
_FOLLOWUP = re.compile(
    r"(?:my\s+order\s+that\s+i\s+made|how\s+long\s+will\s+it\s+take|"
    r"when\s+will\s+it\s+arrive|is\s+it\s+(?:ready|on\s+the\s+way)|"
    r"what\s+about\s+(?:it|that\s+order)|(?:iska|is\s+ka)\s+status\s+(?:kya\s+hai|batao)|"
    r"kab\s+tak\s+(?:aayega|ayega)|यह\s+कब\s+आएगा|इसका\s+स्टेटस\s+बताओ)",
    re.IGNORECASE,
)
# Timing questions for an existing receipt are not catalogue ETA filters. A
# bare timing/location follow-up requires the current visible order context;
# a standalone timing read needs an explicit order reference.
_ETA_CUE = re.compile(
    r"\b(?:how\s+long|how\s+much\s+(?:time|longer)|how\s+many\s+minutes|eta|"
    r"when\s+(?:will|would|is|should)|kitn[aei]\s+(?:time|samay|der|waqt|minute[s]?)|kab)\b"
    r"|कब|कितन[ाेी]\s+(?:समय|देर|टाइम|मिनट)|ईटीए", re.IGNORECASE,
)
_ETA_FOLLOWUP = re.compile(
    r"(?:how\s+(?:long|much\s+time|much\s+longer|many\s+minutes)"
    r"(?:\s+(?:(?:will|would|does|did)\s+(?:it|that)\s+(?:take|need)|"
    r"is\s+(?:it|that)\s+taking|(?:until|till)\s+(?:it\s+)?(?:arrives?|arrive|delivery)|"
    r"left|remaining|for\s+delivery))?|(?:please\s+)?eta(?:\s+(?:please|batao|bataiye))?|ईटीए(?:\s+बताओ)?|"
    r"when\s+(?:(?:will|would)\s+(?:it|that)\s+(?:arrive|come|get\s+here|reach\s+me|be\s+delivered)|"
    r"is\s+(?:it|that)\s+(?:arriving|coming|being\s+delivered)|"
    r"should\s+(?:i|we)\s+expect\s+(?:it|that))|"
    r"(?:(?:iska|is\s+ka|uska|delivery)\s+)?kitn[aei]\s+(?:time|samay|der|waqt|minute[s]?)"
    r"(?:\s+(?:aur\s+)?(?:lageg[ai]|lageng[ei]|lagenge|baaki\s+hai))?|"
    r"(?:(?:इसमें|इसके लिए|इसको)\s+)?कितन[ाेी]\s+(?:समय|देर|टाइम|मिनट)"
    r"(?:\s+(?:और\s+)?(?:लगेग[ाीे]|लगेंगे|बाकी\s+है))?"
    r"|kitn[aei]\s+(?:time|samay|der|waqt|minute[s]?)\s+(?:mein|me|men)\s+"
    r"(?:aa\s*jaa?yeg[ai]|aa\s*jaeg[ai]|pahunch\s+jaa?yeg[ai])"
    r"|कितन[ाेी]\s+(?:समय|देर|टाइम|मिनट)\s+में\s+"
    r"(?:आ\s*जाएग[ाी]|पहुँच\s+जाएग[ाी]|पहुंच\s+जाएग[ाी]))", re.IGNORECASE,
)
_LOCATION_FOLLOWUP = re.compile(
    r"(?:where(?:'s|\s+is)\s+(?:it|that)|where\s+has\s+it\s+reached|"
    r"is\s+(?:it|that)\s+(?:out\s+for\s+delivery|ready|on\s+the\s+way)(?:\s+yet)?|"
    r"(?:yeh?|wo|woh|iska|uska)\s+kaha[n]?\s+hai|"
    r"(?:abhi\s+tak\s+)?kaha[n]?\s+(?:pahuch(?:a|i)|pahunch(?:a|i)|pahuncha)(?:\s+hai)?|"
    r"(?:यह|ये|वह|वो|इसका)\s+(?:कहाँ|कहां)\s+है)", re.IGNORECASE,
)
_CANCEL_STATUS = re.compile(
    r"(?:(?:is|was|has|did)\s+(?:it|(?:my|the|this|that)\s+order|order)\s+"
    r"(?:(?:been|be|get|got)\s+)?cancell?ed(?:\s+(?:now|yet|already))?|"
    r"(?:ab\s+)?(?:(?:mera|mere|meri)\s+)?(?:order\s+)?cancel\s+ho\s+gay[ai]\s+kya|"
    r"(?:(?:मेरा|मेरे|इस)\s+)?(?:ऑर्डर|आर्डर)\s+(?:रद्द|कैंसल|कैंसिल)\s+"
    r"(?:हुआ|हो\s+गया)\s+क्या)", re.IGNORECASE,
)
_ORDER_REF = re.compile(
    r"\b(?:my|our|the|this|that|latest|last|previous|current|mera|mere|meri|is|us)\s+"
    r"(?:[\w() -]{1,100}\s+)?orders?\b|"
    r"\b(?:order\s+(?:id|number|from|of|for)|(?:order\s+)?#[A-Za-z0-9_-]+)\b|"
    r"\b(?:i|we)\s+(?:just\s+)?(?:ordered|placed\s+(?:my|our|the)\s+order)\b|"
    r"(?:मेरा|मेरे|मेरी|इस|उस|आखिरी)\s+[^।?]{0,100}?(?:ऑर्डर|आर्डर|आदेश)",
    re.IGNORECASE,
)
_PAST_ORDER = re.compile(r"\b(?:i|we)\s+(?:just\s+)?ordered\b", re.IGNORECASE)
_PROSPECTIVE_TIME = re.compile(
    r"\b(?:if|when|before)\s+(?:i|we)\s+(?:(?:were\s+to|want\s+to|were\s+going\s+to)\s+)?"
    r"(?:order|place\s+(?:a|an|my|our)\s+order)\b|"
    r"\b(?:to|can\s+i|could\s+i|should\s+i)\s+order\b", re.IGNORECASE,
)
_TIME_NAME_LEAD = re.compile(
    r"^(?:how\s+(?:long|much\s+time|many\s+minutes)|when|where)\b"
    r"(?:\s+(?:will|would|does|did|is|has|should))?"
    r"(?:\s+(?:for|until|till|about))?\s*", re.IGNORECASE,
)
_PAST_MODIFIER = re.compile(
    r"(?:(?:just\s+right\s+now|just\s+now|right\s+now|just|now|earlier|today|recently|"
    r"a\s+moment\s+ago|a\s+few\s+minutes\s+ago|please)(?:[\s,;]+|$))+", re.IGNORECASE,
)
_POSSESSIVE_DISH = re.compile(
    r"\b(?:my|mera|mere|meri)\s+(?P<dish>[^?!,;]{1,100}?)\s+order\b|"
    r"(?:मेरा|मेरे|मेरी)\s+(?P<hi>[^?!,;।]{1,100}?)\s+(?:ऑर्डर|आर्डर)", re.IGNORECASE,
)
_TIMING_TAIL = re.compile(
    r"\s+(?:(?:how\s+(?:long|much\s+time|many\s+minutes)|when\s+(?:will|would|is)|eta)\b.*|"
    r"(?:(?:will|would|does)\s+)?(?:arrives?|arriving|take|reach(?:es)?|come[s]?|be\s+delivered)"
    r"(?:\s+(?:to\s+deliver|to\s+me|please|yet))?|\bplease)$", re.IGNORECASE,
)
_DISH_STATUS = (
    re.compile(
        r"^(?:please\s+)?(?:track|where(?:'s|\s+is))\s+my\s+(?P<dish>.+?)\s+order$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:(?:my|the)\s+)?order\s+(?:of|for)\s+(?P<dish>.+)$", re.IGNORECASE
    ),
    re.compile(
        r"^mer[aei]\s+(?P<dish>.+?)\s+ready\s+(?:hua|hai)(?:\s+kya)?$", re.IGNORECASE
    ),
    re.compile(r"^मेरे\s+(?P<dish>.+?)\s+का\s+क्या\s+हुआ$"),
)
_FOLLOWUP_DISH = re.compile(
    r"^(?:for|about)\s+(?:the\s+|my\s+)?(?P<dish>.+)$", re.IGNORECASE
)
_VENUE_STATUS = re.compile(r"\border\s+(?:from|at)\s+(?P<venue>.+)$", re.IGNORECASE)
# Refusal to show/track is different from a query about a negative status
# ("is my order not ready?"). Keep those separate before performing a read.
_READ_REFUSAL = re.compile(
    r"\b(?:don't|dont|do not|never|no need to|stop)\s+"
    r"(?:(?:please|ever)\s+)?(?:track(?:ing)?|show(?:ing)?|tell|check|display|look\s+up|give|fetch)\b"
    r"|\b(?:mat|nahi|nahin)\s+(?:batao|batana|dikhao|dikhana|track|check|show)\b"
    r"|(?:मत|नहीं|नही)\s+(?:बताओ|बताना|दिखाओ|दिखाना|ट्रैक|चेक)",
    re.IGNORECASE,
)
_SIDE_EFFECT = re.compile(
    r"\b(?:add|remove|swap|replace|checkout|reorder|place|buy|purchase)\b",
    re.IGNORECASE,
)
_HINGLISH = re.compile(
    r"\b(?:mera|mere|meri|kaha[n]?|kab|aayeg[ai]|ayeg[ai]|batao|kya|kar\s*do|karo|bhai|hai|hua|kitn[aei]|lageg[ai]|samay|der)\b",
    re.IGNORECASE,
)
_EXPLICIT_TARGET = re.compile(
    rf"\border\s+(?P<id>{_OPAQUE})(?=\s|$|[?.!,])", re.IGNORECASE
)
_ID_LABEL = re.compile(
    rf"(?:\border\s+(?:id|number)|ऑर्डर\s+आईडी)\s*[:#]?\s*(?P<id>{_ID})(?=\s|$|[?.!,।])",
    re.IGNORECASE,
)
_ID_LABEL_PRESENT = re.compile(r"\border\s+(?:id|number)\b|ऑर्डर\s+आईडी", re.IGNORECASE)
_TRACK_UNKNOWN_SUFFIX = re.compile(
    r"^(?:please\s+)?(?:track|where(?:'s|\s+is))\s+(?:(?:my|the)\s+)?order\s+(.+)$",
    re.IGNORECASE,
)
_KNOWN_READ_SUFFIX = re.compile(
    r"(?:please|now|(?:ka\s+)?status(?:\s+(?:batao|kya\s+hai))?|(?:is\s+it\s+)?(?:ready|accepted|on\s+the\s+way|delivered)(?:\s+yet)?)",
    re.IGNORECASE,
)

# Only literal well-known Hindi dish names map to the catalogue's English
# names. No fuzzy substitution, and no model-created translations.
_HINDI_DISHES = {
    "गुलाब जामुन": "gulab jamun",
    "डोसा": "dosa",
    "दोसा": "dosa",
    "मसाला डोसा": "masala dosa",
    "इडली": "idli",
    "बिरयानी": "biryani",
    "रसमलाई": "rasmalai",
    "वड़ा पाव": "vada pav",
    "पाव भाजी": "pav bhaji",
    "वडा पाव": "vada pav",
}


@dataclass(frozen=True)
class OrderRequest:
    operation: OrderOperation
    target: TargetKind = "current"
    value: str | None = None
    language: Language = "en"
    eta: bool = False
    qualifier: Literal["latest", "focus"] | None = None
    # Additional exact read filters. Never use them to authorize cancellation.
    dish: str | None = None
    venue: str | None = None


@dataclass(frozen=True)
class OrderSelection:
    order_id: str | None = None
    reason: Literal["found", "missing", "unavailable", "ambiguous"] = "found"


def _language(text: str) -> Language:
    if re.search(r"[\u0900-\u097f]", text):
        return "hi"
    if _HINGLISH.search(text):
        return "hinglish"
    return "en"


def _clean(text: str) -> str:
    # Normalize whitespace but do not normalize/case-fold opaque identifiers.
    return " ".join(text.replace("’", "'").split()).strip(" \n.!?,।")


def _explicit_id(text: str) -> tuple[TargetKind, str | None] | None:
    hashes = re.findall(rf"#({_ID})(?=\s|$|[?.!,।])", text)
    if "#" in text:
        if text.count("#") != 1 or len(hashes) != 1:
            return "invalid", None
        return "id", hashes[0]
    labelled = list(_ID_LABEL.finditer(text))
    if _ID_LABEL_PRESENT.search(text):
        if len(labelled) != 1:
            return "invalid", None
        return "id", labelled[0]["id"]
    bare = list(_EXPLICIT_TARGET.finditer(text))
    if bare:
        if len(bare) != 1:
            return "invalid", None
        return "id", bare[0]["id"]
    return None


def _relative(text: str) -> Literal["latest", "focus", "conflict"] | None:
    latest = bool(
        re.search(rf"(?:\b{_LATEST}\b|आखिरी|अंतिम)\s+{_ORDER}", text, re.IGNORECASE)
    )
    focus = bool(
        re.search(
            rf"\b(?:this|that|is|us)\s+(?:{_LATEST}\s+)?order\b|(?:इस|उस)\s+(?:{_LATEST}\s+)?(?:ऑर्डर|आर्डर)",
            text,
            re.IGNORECASE,
        )
    )
    if latest and focus:
        return "conflict"
    if latest:
        return "latest"
    if focus:
        return "focus"
    return None


def _target(
    text: str, *, context: bool, cancellation: bool = False
) -> tuple[TargetKind, str | None]:
    explicit = _explicit_id(text)
    if explicit is not None:
        return explicit
    relative = _relative(text)
    if relative == "conflict":
        return "invalid", None
    if relative:
        return relative, None
    if cancellation:
        return "current", None
    if venue := _VENUE_STATUS.search(text):
        return "venue", venue["venue"]
    for pattern in _DISH_STATUS:
        if match := pattern.search(text):
            dish = match["dish"].strip()
            if dish.casefold() not in {"last", "latest", "the", "this", "that"}:
                return "dish", dish
    if context:
        if dish := _FOLLOWUP_DISH.fullmatch(text):
            return "dish", dish["dish"]
        if _FOLLOWUP.fullmatch(text):
            return "focus", None
    if (
        suffix := _TRACK_UNKNOWN_SUFFIX.fullmatch(text)
    ) and not _KNOWN_READ_SUFFIX.fullmatch(suffix[1]):
        # A one-word opaque/short identifier is an explicit lookup, not
        # permission to return whichever recent order happens to exist.
        if re.fullmatch(_ID, suffix[1]):
            return "id", suffix[1]
        return "invalid", None
    return "current", None


def _trim_read_name(value: str) -> str:
    return _TIMING_TAIL.sub("", value.strip()).strip(" ,;?.!")


def _read_names(text: str) -> tuple[str | None, str | None, bool]:
    """Bounded exact dish/venue referents from an explicit receipt question.

    Never match these against the live menu. The immutable owned receipt is
    the only source from which a named tracking reference may be resolved.
    """
    if past := _PAST_ORDER.search(text):
        # Past-tense references may put the exact name before or after
        # "I ordered". Consume only recognized grammatical scaffolding;
        # anything else must be grounded in the receipt, never dropped.
        before = _TIME_NAME_LEAD.sub("", text[:past.start()].strip())
        before = re.sub(r"\s+(?:that|which)$", "", before.strip(), flags=re.IGNORECASE)
        after = text[past.end():].strip(" ,;?.!")
        cues = [m.start() for pattern in (_ETA_CUE, _STATUS_CUE) if (m := pattern.search(after))]
        if cues:
            after = after[:min(cues)].strip(" ,;?.!")
        after = _PAST_MODIFIER.sub("", after).strip(" ,;?.!")
        after = re.sub(r"\s+(?:just\s+(?:right\s+)?now|right\s+now|earlier|today|recently|please)$", "", after, flags=re.IGNORECASE)
        if after.casefold() in {"it", "that", "take", "arrive", "arrives", "come", "comes", "be delivered"}:
            after = ""
        before = re.sub(r"^(?:my|the|our)\s+", "", before, flags=re.IGNORECASE)
        after = re.sub(r"^(?:my|the|our)\s+", "", after, flags=re.IGNORECASE)
        generic = {"", "order", "food", "it", "that", "this", "i", "we"}
        named = [x for x in (before, after) if x.casefold() not in generic]
        # Do not silently drop the second competing subject or a clause
        # that cannot be grounded to one exact receipt name.
        if len(named) > 1:
            return None, None, False
        if not named:
            return None, None, True
        name = named[0]
        pair = re.fullmatch(r"(.+?)\s+(?:from|at)\s+(.+)", name, re.IGNORECASE)
        if pair:
            dish, venue = pair[1].strip(), pair[2].strip()
            if dish.casefold() in {"order", "food", "it", "that", "this"}:
                return None, venue, True
            return dish, venue, True
        return name, None, True
    named_dish = None
    if possessive := _POSSESSIVE_DISH.search(text):
        name = (possessive["dish"] or possessive["hi"]).strip()
        name = re.sub(r"\s+(?:ka|ke|ki|का|के|की)$", "", name, flags=re.IGNORECASE)
        if name.casefold() not in {"last", "latest", "most recent", "previous", "current", "this", "that"}:
            named_dish = name
    # If a named reference accompanies an exact order ID, both must agree.
    # A conflicting dish/restaurant is never silently ignored in favor of ID.
    if (explicit := _explicit_id(text)) and explicit[0] == "id" and explicit[1]:
        ident = re.escape(explicit[1])
        suffix = re.search(rf"(?<![\w-]){ident}\s+(?P<sep>from|at|of|for)\s+(?P<name>.+)", text, re.IGNORECASE)
        if suffix:
            name = _trim_read_name(suffix["name"])
            if suffix["sep"].casefold() in {"from", "at"}:
                return named_dish, name, True
            if pair := re.fullmatch(r"(.+?)\s+(?:from|at)\s+(.+)", name, re.IGNORECASE):
                return pair[1], pair[2], named_dish is None or _name(named_dish) == _name(pair[1])
            return name, None, named_dish is None or _name(named_dish) == _name(name)
        # Strip only the syntactically recognized explicit ID from a
        # preceding named reference, retaining any exact dish or venue.
        text = re.sub(rf"\s+(?:#|(?:id|number)\s*[:#]?\s*)?{ident}(?=\s|$|[?.,!])", "", text)
    if venue := _VENUE_STATUS.search(text):
        return named_dish, _trim_read_name(venue["venue"]), True
    for pattern in _DISH_STATUS:
        if match := pattern.search(text):
            name = _trim_read_name(match["dish"])
            # Relative order selectors are not literal dish names. Keep the
            # pre-existing latest/focus resolver authoritative for them.
            if name.casefold() in {"last", "latest", "most recent", "previous", "current", "the", "this", "that"}:
                continue
            if pair := re.fullmatch(r"(.+?)\s+(?:from|at)\s+(.+)", name, re.IGNORECASE):
                return pair[1], pair[2], True
            return name, None, True
    return named_dish, None, True


def parse_order_request(text: str, *, context: bool = False) -> OrderRequest | None:
    """Read the utterance only; no model response or memory can authorize a write."""
    s = _clean(text)
    if not s:
        return None
    language = _language(s)
    has_order = re.search(_ORDER, s, re.IGNORECASE) is not None
    cancel_cue = re.search(_CANCEL, s, re.IGNORECASE) is not None
    # An exact status question after cancellation is a receipt read, not a
    # disguised cancellation command. A pronoun requires visible context.
    if (has_order or context) and _CANCEL_STATUS.fullmatch(s):
        target, value = _target(s, context=context) if has_order else ("focus", None)
        return OrderRequest("track", target, value, language)
    if cancel_cue and (has_order or (context and re.search(r"\bit\b|इसे|उसको", s))):
        if any(p.fullmatch(s) for p in (_EN_CANCEL_HELP, _HINGLISH_CANCEL_HELP, _HINDI_CANCEL_HELP)):
            target, value = _target(s, context=context, cancellation=True)
            relative = _relative(s)
            if relative == "conflict":
                return OrderRequest("clarify", language=language)
            return OrderRequest(
                "cancel_help", target, value, language,
                qualifier=relative if target == "id" else None,
            )
        # A question mark anywhere, a conditional, a negation/retraction, a
        # trailing noun such as `tracking`, and every compound phrase fail
        # these full-utterance command patterns. Do not dispatch cancellation
        # or fall through into a food/cart action in that situation.
        if "?" in text or not any(
            p.fullmatch(s) for p in (_EN_CANCEL, _HINGLISH_CANCEL, _HINDI_CANCEL)
        ):
            return OrderRequest("clarify", language=language)
        target, value = _target(s, context=context, cancellation=True)
        relative = _relative(s)
        if relative == "conflict":
            return OrderRequest("clarify", language=language)
        return OrderRequest(
            "cancel",
            target,
            value,
            language,
            qualifier=relative if target == "id" else None,
        )

    eta = bool(_ETA_CUE.search(s))
    followup_eta = bool(_ETA_FOLLOWUP.fullmatch(s))
    followup_location = bool(_LOCATION_FOLLOWUP.fullmatch(s))
    # The existing order-status cues retain their meaning; new time queries
    # are admitted only with a past/possessive/explicit-order anchor or an
    # immediate complete deictic reference, not a prospective food action.
    past_read = bool(_PAST_ORDER.search(s) and (eta or _STATUS_CUE.search(s)))
    # A time filter for a not-yet-placed order stays in the browse workflow,
    # even if a prior order exists. An explicit ID remains an owned read.
    if eta and _PROSPECTIVE_TIME.search(s) and not _explicit_id(s) and not past_read:
        return None
    owned_time_ref = eta and bool(_ORDER_REF.search(s) or (has_order and _explicit_id(s)))
    status_read = bool(has_order and _STATUS_CUE.search(s)) or bool(
        _FOOD_STATUS.fullmatch(s) or owned_time_ref or past_read
    )
    followup_read = context and bool(
        _FOLLOWUP.fullmatch(s) or _FOLLOWUP_DISH.fullmatch(s) or followup_eta or followup_location
    )
    dish_read = any(p.fullmatch(s) for p in _DISH_STATUS[2:])
    if not (status_read or followup_read or dish_read):
        return None
    if _READ_REFUSAL.search(s):
        return OrderRequest("decline", language=language)
    if _SIDE_EFFECT.search(s):
        # No mixed read/write dispatch: the user can issue separate commands.
        return OrderRequest("clarify", language=language)
    target, value = _target(s, context=context)
    if context and (followup_eta or followup_location):
        target, value = "focus", None
    dish, venue = (None, None)
    if owned_time_ref or past_read or (status_read and has_order and _ORDER_REF.search(s)):
        dish, venue, grounded_shape = _read_names(s)
        if not grounded_shape:
            return OrderRequest("track", "invalid", language=language, eta=eta)
        if target not in {"id", "invalid", "latest", "focus"}:
            if dish is not None:
                target, value = "dish", dish
            elif venue is not None:
                target, value = "venue", venue
    relative = _relative(s)
    if relative == "conflict":
        return OrderRequest("clarify", language=language)
    return OrderRequest(
        "track", target, value, language, eta, relative if target == "id" else None,
        dish=dish, venue=venue,
    )


def _name(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"[\w\u0900-\u097f]+", value))


def _dish_matches(value: str, row) -> bool:
    target = _name(value)
    target = _HINDI_DISHES.get(target, target)
    if not target:
        return False
    for item in (row.snapshot or {}).get("items", []):
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            continue
        name = item["name"]
        if target in {_name(name), _name(name.split("(", 1)[0])}:
            return True
    return False


def _active(row) -> bool:
    return status(row)["status"] not in {"DELIVERED", "CANCELLED"}


def select_owned_order(
    db, actor_id: str, cart_id: str | None, request: OrderRequest, focus_id: str | None
) -> OrderSelection:
    """Resolve a specific owned order. No fallback after explicit target failure.

    A group-view lookup stays on that authorized cart; a personal view may
    explicitly look up any owned order, including its own group checkout.
    The track/cancel commerce tool repeats ownership and state checks when it
    actually executes, so this query confers no extra privilege.
    """
    query = select(d.Order).where(d.Order.owner == actor_id)
    if cart_id and cart_id != actor_id:
        query = query.join(d.Preview, d.Order.checkout == d.Preview.id).where(
            d.Preview.cart == cart_id
        )
    query = query.order_by(d.Order.created.desc(), d.Order.id.desc())
    def matches_reference(row):
        if request.dish is not None and not _dish_matches(request.dish, row):
            return False
        if request.venue is not None:
            venue = _name(request.venue)
            if not venue or _name(str((row.snapshot or {}).get("restaurant", ""))) != venue:
                return False
        return True

    if request.target == "invalid":
        return OrderSelection(reason="unavailable")
    if request.target in {"id", "focus"}:
        identifier = request.value if request.target == "id" else focus_id
        if not identifier:
            return OrderSelection(reason="ambiguous")
        order = db.scalar(query.where(d.Order.id == identifier))
        if order is None or not matches_reference(order):
            return OrderSelection(reason="unavailable")
        # An explicit ID must agree with every relative reference in the
        # utterance; an old ID cannot override 'latest' or 'this order'.
        if request.qualifier == "focus" and identifier != focus_id:
            return OrderSelection(reason="ambiguous")
        if request.qualifier == "latest":
            newest = db.scalar(query.limit(1))
            if newest is None or newest.id != identifier:
                return OrderSelection(reason="ambiguous")
        return OrderSelection(order.id)
    if request.target == "latest":
        order = db.scalar(query.limit(1))
        if order is None:
            return OrderSelection(reason="missing")
        return OrderSelection(order.id) if matches_reference(order) else OrderSelection(reason="unavailable")

    # Bound generic/history inspection. An incomplete candidate set cannot
    # safely resolve a supposedly unique target. Explicit IDs still work.
    orders = list(db.scalars(query.limit(51)))
    if len(orders) > 50:
        return OrderSelection(reason="ambiguous")
    if request.target == "dish":
        orders = [row for row in orders if _dish_matches(request.value or "", row)]
    elif request.target == "venue":
        venue = _name(request.value or "")
        orders = [
            row
            for row in orders
            if venue and _name(str((row.snapshot or {}).get("restaurant", ""))) == venue
        ]
    orders = [row for row in orders if matches_reference(row)]
    if not orders:
        return OrderSelection(
            reason="unavailable" if request.target in {"dish", "venue"} else "missing"
        )
    active = [row for row in orders if _active(row)]
    candidates = active or orders
    if len(candidates) != 1:
        return OrderSelection(reason="ambiguous")
    return OrderSelection(candidates[0].id)


def order_reply(receipt: dict, request: OrderRequest) -> str:
    state = receipt["status"].lower().replace("_", " ")
    if request.language == "en":
        message = "Order " + state + "."
    elif request.language == "hinglish":
        message = f"Aapka order {state} hai."
    else:
        state_hi = {
            "placed": "दर्ज हो गया है",
            "accepted": "स्वीकार कर लिया गया है",
            "preparing": "तैयार हो रहा है",
            "out for delivery": "डिलीवरी के लिए निकल चुका है",
            "delivered": "पहुँच गया है",
            "cancelled": "रद्द हो गया है",
        }
        message = f"आपका ऑर्डर {state_hi.get(state, state)}।"
    if request.operation == "cancel_help":
        # The receipt came from the same actor-scoped tracking tool as an
        # ordinary status read. Do not manufacture a pending question or yes
        # capability. Offer only the already-supported literal command with
        # the server's exact ID and current eligibility; commerce revalidates
        # eligibility independently if the user actually sends that command.
        identifier = receipt.get("order_id")
        eligible = receipt.get("can_cancel") is True and isinstance(identifier, str) and re.fullmatch(_ID, identifier)
        if request.language == "en":
            message += " I haven’t changed this order."
            message += (
                f" To cancel this exact order, type: cancel order #{identifier}"
                if eligible else " This order is not eligible for cancellation now."
            )
        elif request.language == "hinglish":
            message += " Maine is order ko badla nahi hai."
            message += (
                f" Isi order ko cancel karne ke liye likhiye: cancel order #{identifier}"
                if eligible else " Ab is order ko cancel nahi kar sakte."
            )
        else:
            message += " मैंने इस ऑर्डर में कोई बदलाव नहीं किया है।"
            message += (
                f" इसी ऑर्डर को रद्द करने के लिए लिखें: cancel order #{identifier}"
                if eligible else " अभी इस ऑर्डर को रद्द नहीं किया जा सकता।"
            )
        return message
    # eta_minutes is the recorded original estimate, not an observed live
    # countdown; don't invent remaining minutes or promise a delivery time.
    eta = receipt.get("eta_minutes")
    if request.eta and state not in {"delivered", "cancelled"} and type(eta) is int:
        if request.language == "en":
            message += f" The original delivery estimate was {eta} minutes."
        elif request.language == "hinglish":
            message += f" Order karte waqt delivery estimate {eta} minute tha."
        else:
            message += f" ऑर्डर करते समय डिलीवरी का अनुमान {eta} मिनट था।"
    if request.eta and state not in {"delivered", "cancelled"}:
        if request.language == "en":
            message += " I don't have a live remaining-time estimate."
        elif request.language == "hinglish":
            message += " Live remaining time available nahi hai."
        else:
            message += " अभी बचे हुए समय का लाइव अनुमान उपलब्ध नहीं है।"
    return message
