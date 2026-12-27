"""Literal, bounded named replacement language; never authorize a new addition."""
import re
from dataclasses import dataclass

from .cart_actions import negative_action, norm

_PREFIX = r"(?:(?:please|actually|now|just|yeah|yes|okay|ok)\s+)*"
_CART_END = re.compile(r"\s+(?:in|from)\s+(?:my|the|this)\s+cart$")
_STOP = re.compile(r"\b(?:if|unless|suppose|maybe|don't|do not|never|not|mat|nahi|nahin)\b|म\s*त\b")
_ACTION = re.compile(r"\b(?:swap|replace)\b")
_REF = {"it", "that", "this", "these", "those", "them", "this item", "the item", "my item", "item", "cart item", "isko", "ise", "isey"}


@dataclass(frozen=True)
class NamedSwap:
    target: str
    replacement: str
    cart_explicit: bool = False
    continuation: bool = False


def swap_shaped(text):
    """Recognise swap clauses, including cancelled/conditional ones, not catalogue text."""
    s = text.casefold().replace("’", "'").strip()
    return bool(re.match(_PREFIX + r"(?:swap|replace)\b", s)
                or (_ACTION.search(s) and (negative_action(s) or _STOP.search(s))))


def named_swap(text):
    """One complete action, not a substring or generated model intent.

    The existing comparative milder-swap route remains separate. Unconsumed
    filters, quantities and compound actions cannot match an exact SKU later.
    """
    s = " ".join(text.casefold().replace("’", "'").strip(" \n.!?,").split())
    if negative_action(s) or _STOP.search(s) or len(s) > 280:
        return None
    s = re.sub(_PREFIX, "", s, count=1)
    s = s.removesuffix(" please")
    cart_explicit = bool(_CART_END.search(s))
    s = _CART_END.sub("", s)
    match = re.fullmatch(r"(swap|replace)\s+(?:(.+?)\s+)?(?:for|with|to)\s+(.+)", s)
    if match is None:
        return None
    verb, target, replacement = match.groups()
    if len(target or "") > 120 or len(replacement) > 160:
        return None
    if any(x in replacement for x in (";", "?", "!", ",")) or re.search(
        r"\b(?:and|aur|then|but)\s+(?:add|order|remove|swap|replace|make|set|change)\b", replacement,
    ):
        return None
    target = (target or "").removeprefix("my ").removeprefix("the ")
    target = _CART_END.sub("", target)
    target = "" if target in _REF else target
    # A continuation must be backed by the exact replacement question, never
    # act on another view or after New chat silently.
    continuation = verb == "replace" and match[2] is None
    return NamedSwap(target, replacement.removeprefix("the "), cart_explicit, continuation)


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
