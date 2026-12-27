"""Literal, bounded named replacement language; never authorize a new addition."""
import re
from dataclasses import dataclass

from .cart_actions import negative_action, norm

# Historical scoped answer grammar is unchanged. The typo repair belongs
# only to a complete direct replacement command, not an ambiguous choice.
_PREFIX = r"(?:(?:please|actually|now|just|yeah|yes|okay|ok)\s+)*"
_SWAP_PREFIX = r"(?:(?:please|actually|now|just|yeah|yes|okay|ok)\s+|actual(?:,\s*|\s+))*"
_CART_END = re.compile(r"\s+(?:in|from)\s+(?:my|the|this)\s+cart$")
_STOP = re.compile(r"\b(?:if|unless|suppose|maybe|don't|do not|never|not|mat|nahi|nahin)\b|म\s*त\b")
_ACTION = re.compile(r"\b(?:swap|replace)\b")
_CHANGE = re.compile(r"change\s+(.+?)\s+to\s+(.+)")
_CART_TO = re.compile(r"(.+?)\s+in\s+(?:my|the|this)\s+cart\s+to\s+(.+)")
_REMOVE_ADD = re.compile(r"remove\s+(.+?)\s+(?:and|aur)(?:\s+then)?\s+add\s+(.+)")
# Denial alone accepts more separators than the literal atomic operation.
# A poorly formed two-action request must not become a partial add/remove.
_REMOVE_ADD_SHAPE = re.compile(
    r"\bremove\s+.{1,160}?(?:\s+(?:and|aur|then|plus)(?:\s+then)?\s+|\s*[,;.:&+]\s*|\s+)add\b"
)
_QUESTION = re.compile(r"[?？؟⁇⁈⁉‽]")
_VALUE = re.compile(
    r"(?:₹?\s*[-+]?\d+(?:[.,]\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|ek|do|teen|एक|दो|तीन)"
    r"(?:\s*(?:rupees?|rs\.?|inr|items?|pieces?|servings?))?", re.IGNORECASE,
)
_REF = {"it", "that", "this", "these", "those", "them", "this item", "the item", "my item", "item", "cart item", "isko", "ise", "isey"}


@dataclass(frozen=True)
class NamedSwap:
    target: str
    replacement: str
    cart_explicit: bool = False
    continuation: bool = False
    # New repair clauses are deliberately checked against the admitted cart.
    literal_repair: bool = False
    single_unit: bool = False
    previous_line: bool = False


def _target_phrase(text):
    return _CART_END.sub("", text.removeprefix("my ").removeprefix("the "))


def _known_target(text, dishes, restaurants):
    if not dishes or not restaurants:
        return False
    phrase, _, valid = split_venue(_target_phrase(text), restaurants)
    return valid and bool(exact_dish_ids(phrase, dishes))


def _strip_one(text):
    return re.sub(r"^(?:one|1)\s+", "", text, count=1)


def _quoted(text):
    return text.strip().startswith(("'", '"', "‘", "“")) or text.strip().endswith(("'", '"', "’", "”"))


def _repair_parts(s, dishes, restaurants):
    """Only exact food-to-food repairs, never an unrelated budget/quantity change."""
    if match := _REMOVE_ADD.fullmatch(s):
        target, replacement = map(_strip_one, match.groups())
        if _known_target(target, dishes, restaurants) and _known_target(replacement, dishes, restaurants):
            return target, replacement, True, True
        return None
    if match := _CART_TO.fullmatch(s):
        target, replacement = match.groups()
        if _known_target(target, dishes, restaurants) and _known_target(replacement, dishes, restaurants):
            return target, replacement, True, False
        return None
    if match := _CHANGE.fullmatch(s):
        target, replacement = match.groups()
        food = _known_target(replacement, dishes, restaurants)
        comparative = replacement in {"less spicy", "something less spicy"}
        if (food or comparative) and (
            _known_target(target, dishes, restaurants) or (_target_phrase(target) in _REF and food)
        ):
            return target, replacement, bool(_CART_END.search(target)), False
    return None


def _repair_shape(s, dishes, restaurants):
    """Denial-only: a malformed food replacement is not ordinary browsing."""
    if _REMOVE_ADD_SHAPE.search(s):
        return True
    match = _CART_TO.fullmatch(s) or _CHANGE.fullmatch(s)
    if match is None:
        return False
    target, replacement = match.groups()
    # Do not steal a numeric/diet/budget/quantity instruction merely because
    # it contains 'in the cart to'; a real food operand is required.
    if _VALUE.fullmatch(replacement.removeprefix("the ")):
        return False
    return _known_target(target, dishes, restaurants) or (
        bool(_CART_TO.fullmatch(s)) and _known_target(replacement, dishes, restaurants)
    ) or (_target_phrase(target) in _REF and _known_target(replacement, dishes, restaurants))


def swap_shaped(text, dishes=None, restaurants=None):
    """Recognise swap clauses, including cancelled/conditional ones, not catalogue text."""
    s = text.casefold().replace("’", "'").strip()
    if re.match(_SWAP_PREFIX + r"(?:swap|replace)\b", s) or re.search(
        r"\bactual(?:,\s*|\s+)(?:swap|replace)\b", s,
    ) or (
        _ACTION.search(s) and (negative_action(s) or _STOP.search(s) or _quoted(s))
    ):
        return True
    body = " ".join(s.strip(" .!?,？؟⁇⁈⁉‽").split())
    body = re.sub(_SWAP_PREFIX, "", body, count=1)
    if _repair_shape(body, dishes, restaurants):
        return True
    if _STOP.search(body) or negative_action(body) or _quoted(body) or _QUESTION.search(s):
        return any(
            _repair_shape(body[m.start():], dishes, restaurants)
            for m in re.finditer(r"\b(?:change|remove)\b", body)
        )
    return False


def named_swap(text, dishes=None, restaurants=None):
    """One complete action, not a substring or generated model intent.

    The existing comparative milder-swap route remains separate. Unconsumed
    filters, quantities and compound actions cannot match an exact SKU later.
    """
    s = " ".join(text.casefold().replace("’", "'").strip(" \n.!?,").split())
    if negative_action(s) or _STOP.search(s) or len(s) > 280:
        return None
    prefix = re.match(_SWAP_PREFIX, s)
    actual_prefix = bool(prefix and re.search(r"\bactual\b", prefix.group()))
    s = re.sub(_SWAP_PREFIX, "", s, count=1)
    s = s.removesuffix(" please")
    cart_explicit = bool(_CART_END.search(s))
    s = _CART_END.sub("", s)
    match = re.fullmatch(r"(swap|replace)\s+(?:(.+?)\s+)?(?:for|with|to)\s+(.+)", s)
    literal_repair = actual_prefix
    single_unit = False
    continuation = False
    if match is not None:
        verb, target, replacement = match.groups()
        continuation = verb == "replace" and match[2] is None
    else:
        parts = _repair_parts(s, dishes, restaurants)
        if parts is None:
            return None
        target, replacement, cart_explicit, single_unit = parts
        literal_repair = True
    # A newly recognized repair clause is a complete request, not a question,
    # quoted suggestion, or multiple utterances. Existing swap grammar keeps
    # its established semantics unchanged.
    if literal_repair and (
        _QUESTION.search(text) or _quoted(text) or re.search(r'[\r\n;:"“”]', text)
        or re.search(r"[.!?।]", s)
    ):
        return None
    if len(target or "") > 120 or len(replacement) > 160:
        return None
    if any(x in replacement for x in (";", "?", "!", ",")) or re.search(
        r"\b(?:and|aur|then|but)\s+(?:add|order|remove|swap|replace|make|set|change)\b", replacement,
    ):
        return None
    target = _target_phrase(target or "")
    target = "" if target in _REF else target
    # A continuation must be backed by the exact replacement question, never
    # act on another view or after New chat silently. Newly admitted pronoun
    # forms additionally need the preceding actual owned cart-line proof.
    return NamedSwap(
        target, replacement.removeprefix("the "), cart_explicit, continuation,
        literal_repair, single_unit, literal_repair and not target and not continuation,
    )


def comparative_swap(request):
    return request is not None and request.replacement in {"less spicy", "something less spicy"}


def exact_dish_ids(phrase, dishes):
    """Exact SKU, base name or a normalized variant before/after its base.

    No fuzzy matching, no hidden menu substitutions and no ordinal guesses.
    Duplicate exact variants remain separate SKUs.
    """
    query = norm(phrase)
    if not query:
        return set()
    if re.fullmatch(r"d\d{4}", query):
        return {query.upper()} if query.upper() in dishes else set()
    result = set()
    for did, dish in dishes.items():
        label = dish["name"]
        base = norm(label.split("(", 1)[0])
        aliases = {norm(label), base}
        variant = re.fullmatch(r"(.+?)\s*\(([^()]+)\)", label)
        if variant:
            aliases.add(norm(variant[2] + " " + variant[1]))
        if query in aliases:
            result.add(did)
    return result


def replacement_answer(text):
    """Conservative exact response to the existing replacement question.

    Wish/order wording can be an answer in this context, not a new basket
    addition. Negative, conditional or compound text is never a selection.
    """
    s = " ".join(text.casefold().replace("’", "'").strip(" \n.!?,").split())
    if negative_action(s) or _STOP.search(s) or len(s) > 180:
        return ""
    s = re.sub(_PREFIX, "", s, count=1)
    s = re.sub(r"^(?:i want|get me|order|choose|pick|i'll have)\s+", "", s)
    s = re.sub(r"^(?:the|my)\s+", "", s)
    return s.removesuffix(" please")


def split_venue(phrase, restaurants):
    """Extract only an exact, fully consumed venue name. Unknowns fail closed."""
    phrase = phrase.strip()
    for sep in (" from ", " at "):
        if sep in phrase:
            dish, venue = phrase.rsplit(sep, 1)
            ids = [rid for rid, row in restaurants.items() if norm(row["name"]) == norm(venue)]
            if len(ids) != 1:
                return dish, None, False
            return dish, ids[0], True
    return phrase, None, True


def multi_target_replacement(phrase, dishes, restaurants):
    """Deny unresolved replacement lists, not literal known dish labels."""
    if not re.search(r"\b(?:and|aur|plus|then)\b|[;&+]|और|तथा", phrase):
        return False
    target, _, valid = split_venue(phrase, restaurants)
    return not (valid and exact_dish_ids(target, dishes))
