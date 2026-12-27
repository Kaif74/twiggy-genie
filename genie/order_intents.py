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

OrderOperation = Literal["track", "cancel", "clarify", "decline"]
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
    r"\b(?:mera|mere|meri|kaha[n]?|kab|aayeg[ai]|ayeg[ai]|batao|kya|kar\s*do|karo|bhai|hai|hua)\b",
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
}


@dataclass(frozen=True)
class OrderRequest:
    operation: OrderOperation
    target: TargetKind = "current"
    value: str | None = None
    language: Language = "en"
    eta: bool = False
    qualifier: Literal["latest", "focus"] | None = None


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


def parse_order_request(text: str, *, context: bool = False) -> OrderRequest | None:
    """Read the utterance only; no model response or memory can authorize a write."""
    s = _clean(text)
    if not s:
        return None
    language = _language(s)
    has_order = re.search(_ORDER, s, re.IGNORECASE) is not None
    cancel_cue = re.search(_CANCEL, s, re.IGNORECASE) is not None
    if cancel_cue and (has_order or (context and re.search(r"\bit\b|इसे|उसको", s))):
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

    status_read = bool(has_order and _STATUS_CUE.search(s)) or bool(
        _FOOD_STATUS.fullmatch(s)
    )
    followup_read = context and bool(
        _FOLLOWUP.fullmatch(s) or _FOLLOWUP_DISH.fullmatch(s)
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
    eta = bool(re.search(r"\b(?:how\s+long|when\s+will|kab)\b|कब", s, re.IGNORECASE))
    relative = _relative(s)
    if relative == "conflict":
        return OrderRequest("clarify", language=language)
    return OrderRequest(
        "track", target, value, language, eta, relative if target == "id" else None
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
    if request.target == "invalid":
        return OrderSelection(reason="unavailable")
    if request.target in {"id", "focus"}:
        identifier = request.value if request.target == "id" else focus_id
        if not identifier:
            return OrderSelection(reason="ambiguous")
        order = db.scalar(query.where(d.Order.id == identifier))
        if order is None:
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
        return OrderSelection(order.id) if order else OrderSelection(reason="missing")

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
    return message
