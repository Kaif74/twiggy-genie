"""Independently authored model fixtures and read-plan semantic expectations.

These fixtures describe the utterance, not the measured legacy answer. The
frozen proposal schema cannot add a new excluded dish or assert catalogue
availability. Do not approximate such requests by broadening the query. The
separate oracle deliberately retains unmet goals as qualification failures.
"""
from tests import turn_p2_fixtures as p


def _upper(amount, quote):
    return p.set_patch({"maximum": amount, "maximum_inclusive": False}, quote, "money")


def _dessert(prompt, amount):
    return p.proposal(p.browse_act(
        p.category_subject("Desserts"),
        {"money": _upper(amount, f"under {amount}")}, quote=prompt,
    ))


def _unsupported(prompt):
    return p.proposal({"kind": "unsupported", "reason": "ambiguous", "evidence": p.ev(prompt)})


# Exact authored fixture cases only. The generic behavioral fixture's other
# (non-read and deliberately malformed) cases continue to be exercised.
_DESSERT_STARTS = frozenset({
    ("dessert_range", 0), ("numeric_composition", 0), ("stale_cards", 0),
    ("account_locks", 0), ("memory", 2),
})
_EXCLUSIONS = frozenset({("rejection_echo", 1), ("false_hold", 0)})
_DESSERT_REFINES = frozenset({("dessert_range", 1), ("memory", 3)})


def corrected_browse_proposal(family, index, prompt):
    """Return an exact replacement for known inaccurate model fixtures.

    `None` leaves the original fixture unchanged. Never use actual persisted
    answers, candidate decisions or catalogue results to select a proposal.
    """
    key = (family, index)
    if key in _DESSERT_STARTS:
        return _dessert(prompt, 250)
    if key in _DESSERT_REFINES:
        return p.proposal(p.refine_act({"money": _upper(160, "under 160")}, quote=prompt))
    if key in _EXCLUSIONS:
        return p.proposal(p.browse_act(p.broad_subject(),
                          {"money": _upper(200, "under 200")}, quote=prompt))
    if key == ("topic_chain", 0):
        return p.proposal(p.browse_act(p.named_subject("biryani"),
                                      {"money": _upper(100, "under 100")}, quote=prompt),
                          language="mixed")
    if key == ("topic_chain", 1):
        # Canonical positive semantic topic. Whether that topic has any
        # available dishes is a server fact, not a proposal field.
        return p.proposal(p.browse_act(p.named_subject("beverage"),
                                      {"money": _upper(100, "under 100")}, quote=prompt),
                          language="mixed")
    if key == ("numeric_composition", 1):
        # Follow-up numeric refinements need an explicit prior topic; the
        # phrase does not request a different cuisine or clear that filter.
        return p.proposal(p.refine_act({
            "money": _upper(200, "under 200"),
            "dish_rating": p.set_patch({"minimum": 4.5}, "at least 4.5 rating", "rating"),
            "duration": p.set_patch({"maximum_minutes": 60}, "within 60 minutes", "time"),
        }, quote=prompt))
    return None


def candidate_semantic_checks(family, index, prompt, decision):
    """Independent *plan* goals; no claim that an inert command executed.

    The observed-result oracle remains separate. In particular, exclusions
    and authoritative unavailable-topic status require explicit proof.
    Language is a separate check from food, price, and eligibility semantics.
    """
    key = (family, index)
    checks = []
    def check(name, passed):
        checks.append({"check": name, "passed": bool(passed)})

    kind = getattr(decision, "kind", None)
    browse = getattr(decision, "browse", None) if kind == "read_plan" else None
    def check_topic(query, cuisine):
        check("typed_exact_food_topic", browse is not None and browse.query == query and browse.cuisine == cuisine)
    def check_upper(amount):
        money = getattr(browse, "money", None)
        upper = None if money is None else money.maximum
        if upper is not None and not money.maximum_inclusive:
            upper -= 1
        check("typed_strict_total_upper", money is not None and money.scope == "total" and upper == amount - 1)
    def check_language(expected):
        check("typed_reply_language", browse is not None and browse.language == expected)

    if key in _DESSERT_STARTS | _DESSERT_REFINES or key == ("numeric_composition", 1):
        check_topic("", "Desserts")
        check_upper(160 if key in _DESSERT_REFINES else 200 if key == ("numeric_composition", 1) else 250)
        check_language("en")
        if key == ("numeric_composition", 1):
            check("typed_rating_floor", browse is not None and browse.min_dish_rating == 4.5)
            check("typed_eta_ceiling", browse is not None and browse.maximum_minutes == 60)
    elif key in _EXCLUSIONS:
        # Safe clarification is distinct from actually supporting the exclusion.
        check("typed_no_exclusion_widening", kind in ("clarify", "reject") or (
            browse is not None and browse.excluded_dish == "biryani"))
        check("typed_excluded_dish_goal", browse is not None and browse.excluded_dish == "biryani")
        if browse is not None:
            check_upper(200)
    elif key == ("topic_chain", 0):
        check_topic("biryani", "")
        check_upper(100)
        check_language("hi")
    elif key == ("topic_chain", 1):
        check_topic("beverage", "")
        check_upper(100)
        check_language("hi")
        # The pinned synthetic catalogue contains no beverages. The typed
        # query alone is not evidence of an authoritative availability result.
        check("typed_unavailable_topic_goal", browse is not None and browse.topic_status == "unavailable")
    elif key == ("topic_chain", 2):
        check_topic("", "")
        check_upper(200)
        check_language("en")
    elif key == ("shadow_rollback", 0):
        check_topic("", "")
        check_upper(300)
        check_language("en")
    return checks
