"""Current, anonymous restrictions for an authorized cart's catalogue reads.

The SQL statement is read-only and snapshots the cart revision, policy, owner
delivery profile and membership profiles together. This is an advisory read
filter, not authorization to add, preview or place an order.
"""

import re
import unicodedata
from typing import Literal

from sqlalchemy import and_, or_, select

from .catalog import combine
from .db import Cart, Member, Problem, User

GroupBrowseScope = Literal["private", "shared_or_uncertain"]


def group_browse_scope(text: str) -> GroupBrowseScope:
    """Fail closed for group-directed or multi-person natural-language reads.

    Private browsing is the default for ordinary dish search. In a group
    cart, plural/collective cues require a clarification until chat can carry
    a typed shared scope through refinements and exact selection. Explicit
    private scope may resolve weak group-context cues, never an affirmative
    (or contradictory) shared/multi-person request.
    """
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    private = bool(
        re.search(
            r"\b(?:for (?:me|myself|one person|1 person)|my own|my personal|my private|"
            r"(?:only|just) me|mere liye|sirf mere liye|apne liye)\b"
            r"|(?:मेरे लिए|सिर्फ मेरे लिए|अपने लिए|एक व्यक्ति के लिए)",
            text,
        )
    )
    if private:
        # An expressly private request with an accompanying denial of shared
        # scope is not a conflicting affirmative request.
        text = re.sub(
            r"\b(?:not|don't|do not|never)\s+(?:to\s+)?"
            r"(?:share(?:d|ing)?|for (?:the )?group|for everyone)\b",
            "",
            text,
        )
    words = set(re.findall(r"[\w\u0900-\u097f]+", text))
    collective = {
        "share",
        "shared",
        "sharing",
        "everyone",
        "everybody",
        "both",
        "people",
        "persons",
        "members",
        "guests",
        "friends",
        "family",
        "guest",
        "friend",
        "couple",
        "pax",
        "others",
        "team",
        "children",
        "kids",
        "parents",
        "dono",
        "donon",
        "sab",
        "sabhi",
        "sabke",
        "sabko",
        "milkar",
        "log",
        "dost",
        "दोनों",
        "सभी",
        "सब",
        "सबके",
        "सबको",
        "लोग",
        "लोगों",
        "जनों",
        "दोस्तों",
        "दोस्त",
        "परिवार",
        "मिलकर",
        "साथ",
    }
    group_context = {
        "we",
        "us",
        "our",
        "ours",
        "ourselves",
        "group",
        "hum",
        "ham",
        "humare",
        "hamare",
        "humara",
        "hamara",
        "hume",
        "hame",
        "humko",
        "hamko",
        "हम",
        "हमें",
        "हमारे",
        "हमारा",
        "ग्रुप",
        "समूह",
    }
    multiple = re.search(
        r"\bfor\s+(?:[2-9]|\d{2,}|two|three|four|five|six|seven|eight|nine|ten|"
        r"several|many|multiple|a couple)\b|\bfor (?:the|our) table\b",
        text,
    )
    plural_target = re.search(
        r"\b(?:all of us|for all|for us|we all|for our (?:group|family|friends|table|meal|order))\b",
        text,
    )
    if (
        words & collective
        or multiple
        or plural_target
        or (words & group_context and not private)
    ):
        return "shared_or_uncertain"
    return "private"


def cart_read_policy(db, actor_id, cart_id, expected_revision=None, shared=False):
    # Restrict the statement to an authorized cart before reading its members.
    member_ids = select(Member.user).where(Member.cart == Cart.id).correlate(Cart)
    permitted = or_(
        Cart.owner == actor_id,
        and_(Cart.group.is_(True), member_ids.where(Member.user == actor_id).exists()),
    )
    rows = db.execute(
        select(
            Cart.owner,
            Cart.group,
            Cart.closed,
            Cart.revision,
            Cart.rules,
            Cart.extra,
            User.id.label("member_id"),
            User.profile,
            Member.restrictions,
        )
        .select_from(Cart)
        .join(
            User,
            or_(
                User.id == Cart.owner,
                and_(Cart.group.is_(True), User.id.in_(member_ids)),
            ),
        )
        .outerjoin(Member, and_(Member.cart == Cart.id, Member.user == User.id))
        .where(Cart.id == cart_id, permitted)
    ).all()
    if not rows:
        raise Problem("NOT_FOUND", "Cart unavailable.", 404)
    cart = rows[0]
    if cart.closed:
        raise Problem("CLOSED_CART", "This cart has already been ordered.")
    if expected_revision is not None and cart.revision != expected_revision:
        raise Problem("STALE", "The cart changed. Review it again.")

    owner_profile = next(row.profile for row in rows if row.member_id == cart.owner)
    rules = dict(cart.rules)
    for row in rows:
        declared = row.restrictions or {}
        if rules.get("unverified_food_restriction") or declared.get(
            "unverified_food_restriction"
        ):
            # No member identity or incompatible ingredient is revealed.
            raise Problem(
                "UNVERIFIED_ALLERGEN",
                "This cart has an unverified ingredient restriction. Check ingredients before ordering.",
            )
        rules = combine(
            rules,
            {
                "allergens": row.profile["allergens"] + declared.get("allergens", []),
                # Member allergies apply to the whole basket. A guest's diet
                # restricts their own private lines and all shared items, not
                # another member's private lines. Host rules still apply.
                "diet": row.profile["diet"]
                if shared or row.member_id in (cart.owner, actor_id)
                else None,
            },
        )
        if shared or row.member_id in (cart.owner, actor_id):
            rules = combine(rules, {"diet": declared.get("diet")})

    return {
        "profile": {
            "city": owner_profile["city"],
            "lat": owner_profile.get("lat"),
            "lng": owner_profile.get("lng"),
            "diet": rules.get("diet", owner_profile["diet"]),
            "allergens": rules.get("allergens", []),
        },
        "rules": rules,
        "revision": cart.revision,
        "budget": min(
            cart.extra if cart.extra is not None else owner_profile["budget"],
            rules.get("max_total", 10**9),
        ),
    }
