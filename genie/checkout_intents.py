"""Literal checkout-only language, separate from add/read/budget commands.

Recognition is not authorization: an exact visible typed checkout quote must
still be checked and redeemed by the existing commerce and replay fences.
"""

import re
from typing import Literal

# An explicit placement verb is required. The affirmative alone remains in
# the existing policy, and "yes, add it" is deliberately not a placement.
_ALIAS = re.compile(
    r"(?<!\w)(?:(?:yes|yeah|yep)(?:\s*,\s*|\s+)(?:please\s+)?"
    r"place\s+(?:it|this\s+order|the\s+order|my\s+order)(?:\s+please)?|"
    r"(?:haan|ha|han)(?:\s*,\s*|\s+)(?:please\s+)?"
    r"order\s+(?:kar\s*do|karo|kar\s*dena)(?:\s+please)?|"
    r"(?:हाँ|हां)(?:\s*,\s*|\s+)(?:(?:कृपया|प्लीज)\s+)?"
    r"(?:ऑर्डर|आर्डर)\s+कर\s*(?:दो|दीजिए|दें|देना))(?!\w)",
    re.IGNORECASE,
)


def checkout_statement(text: str) -> str:
    """Normalize a statement without stripping questions/leading quotes."""
    return " ".join(text.strip().casefold().replace("’", "'").split()).rstrip(".!।").rstrip()


def checkout_alias(text: str) -> Literal["approve", "refuse"] | None:
    """New exact explicit placement alias, or a denial-only partial match."""
    clause = checkout_statement(text)
    if _ALIAS.fullmatch(clause):
        return "approve"
    if _ALIAS.search(clause):
        # Questions, quotes, negative/conditional/compound clauses and
        # appended amounts must not fall through to an unrelated Add/search.
        return "refuse"
    return None
