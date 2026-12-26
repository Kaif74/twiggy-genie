import pytest

from genie.money import (
    MoneyRange,
    additional_browse,
    merge_money,
    parse_browse_quantity,
    parse_money,
)


@pytest.mark.parametrize(
    ("text", "minimum", "maximum", "scope"),
    [
        ("under ₹180", None, 179, "total"),
        ("price range 180–250", 180, 250, "total"),
        ("above ₹180", 181, None, "total"),
        ("at least 180", 180, None, "total"),
        ("at most ₹180", None, 180, "total"),
        ("no less than 180", 180, None, "total"),
        ("do not exceed ₹10", None, 10, "total"),
        ("₹180–₹250", 180, 250, "total"),
        ("Between 180 and 250", 180, 250, "total"),
        ("250 se neeche aur 180 se uper", 181, 249, "total"),
        ("१२० से नीचे", None, 119, "total"),
        ("120 ke under", None, 119, "total"),
        ("under INR 120", None, 119, "total"),
        ("under 250, please", None, 249, "total"),
        ("under ₹184.50 total for two", None, 184, "total"),
        ("above ₹92.50", 93, None, "total"),
        ("at least ₹92.50", 93, None, "total"),
        ("exactly ₹92", 92, 92, "total"),
        ("under ₹1,00,000", None, 99999, "total"),
        ("within ₹0.001 lakh", None, 100, "total"),
        ("less than 100 paise", None, 0, "total"),
        ("under ₹100 per item", None, 99, "unit"),
        ("under ₹100 each", None, 99, "unit"),
        ("₹200 in total, not per person", None, 200, "total"),
        ("within my remaining ₹27", None, 27, "remaining"),
        ("under 350 and within 30 minutes", None, 349, "total"),
        ("30 min under 200", None, 199, "total"),
        ("30min se kam, min ₹180", 180, None, "total"),
        ("30 min mai aur ₹250 se kam", None, 249, "total"),
        ("30 min ke andar, min ₹120 and under ₹250", 120, 249, "total"),
        ("rating above 4.8 and under ₹200", None, 199, "total"),
    ],
)
def test_money_parser_exact(text, minimum, maximum, scope):
    parsed = parse_money(text)
    assert not parsed.error and parsed.money is not None, parsed
    assert parsed.money.minimum == minimum and parsed.money.maximum == maximum
    assert parsed.money.scope == scope
    assert parsed.explicit_min == (minimum is not None)
    assert parsed.explicit_max == (maximum is not None)


@pytest.mark.parametrize(
    "text",
    [
        "above 250 and under 180",
        "above 180 and below 180",
        "exactly ₹92.5",
        "under -180",
        "under $1",
        "under USD 10",
        "under ₹1,00",
        "under ₹100; above ₹200",
        "under ₹100 or above ₹200",
        "under ₹100 each and ₹200 total",
        "within ₹1e3",
        "under ₹10000000",
        "under forty",
        "30 min under five hundred",
        "30 min se kam, min one hundred",
        "under .50",
        "under ₹100 per kg",
        "around ₹200",
        "180–250",
        "under 250 and 160",
    ],
)
def test_bad_money_clarifies(text):
    assert parse_money(text).error


@pytest.mark.parametrize(
    "text",
    [
        "under 30 minutes",
        "30min se kam",
        "30 min ke bhitar",
        "30 min se zyada nahi",
        "within 25 mins",
        "show 2 dosa",
        "Dosa Cafe 21",
        "rating above 4.8",
        "show me Vada Pav",
    ],
)
def test_non_money_not_misinterpreted(text):
    assert parse_money(text).money is None and not parse_money(text).error


@pytest.mark.parametrize(
    ("text", "count"),
    [
        ("for two please", 2),
        ("Show me 2 dosa under 300", 2),
        ("two desserts between 180 and 250 total", 2),
        ("for four", 4),
        ("₹200 total for 2 from Dosa Cafe 21", 2),
        ("under 100 each for two people", 2),
        ("for ४", 4),
        ("show me Vada Pav from Dosa Cafe 21", None),
        ("under 350 and within 30 minutes", None),
    ],
)
def test_explicit_browse_quantity(text, count):
    parsed = parse_browse_quantity(text)
    assert not parsed.error and parsed.quantity == count


@pytest.mark.parametrize(
    "text", ["for -2", "show 2.5 dosa", "for 101", "for 0", "for 2 or for 3"]
)
def test_bad_browse_quantity(text):
    assert parse_browse_quantity(text).error


def test_range_slot_merge_and_unit_arithmetic():
    first = parse_money("under 180")
    second = merge_money(first.money, parse_money("250 se neeche aur 180 se uper"))
    assert second == MoneyRange(minimum=181, maximum=249)
    lower = merge_money(second, parse_money("over 190"))
    assert lower == MoneyRange(minimum=191, maximum=249)
    assert second.unit_bounds(2) == (91, 124)
    assert MoneyRange(maximum=99, scope="unit").unit_bounds(2) == (None, 99)
    assert MoneyRange(maximum=27, scope="remaining").unit_bounds(2, available=20) == (
        None,
        10,
    )
    assert parse_money("Badhiya hai, kya 250 se neeche aur 180 se uper").money_only
    assert not parse_money("show dosa under 250").money_only


def test_remaining_hint_does_not_turn_general_alternatives_into_additions():
    assert additional_browse("Find something else I can add within my remaining ₹27")
    assert additional_browse("Show options I can add to my existing cart")
    assert not additional_browse("Show another dessert")
    assert not additional_browse("Show one more option")


def test_bare_context_price_distinct_from_explicit_comparator():
    bare = parse_money("How about ₹160 instead?")
    assert bare.money == MoneyRange(maximum=160) and bare.money_only
    assert not bare.explicit_comparator and not bare.explicit_scope
    explicit = parse_money("How about under ₹160 instead?")
    assert explicit.money == MoneyRange(maximum=159) and explicit.explicit_comparator
    total = parse_money("₹200 in total")
    assert total.explicit_scope and total.money == MoneyRange(maximum=200)


@pytest.mark.parametrize(
    ("text", "minimum", "maximum"),
    [
        ("Show desserts from ₹180 to ₹250", 180, 250),
        ("Show desserts ₹180 to ₹250", 180, 250),
        ("Show desserts 180 to 250 rupees", 180, 250),
        ("Show desserts price range 180 to 250", 180, 250),
        ("Show desserts not under ₹180", 180, None),
        ("Show desserts not over ₹180", None, 180),
        ("Show desserts 180 se kam nahi", 180, None),
        ("Show desserts 180 se upar nahi", None, 180),
        ("under 500 but cap it at 50", None, 50),
        ("under ₹500 but cap it at ₹100", None, 100),
        ("under 500 but cap it to 90", None, 90),
    ],
)
def test_review_money_boundary_and_cap_alias(text, minimum, maximum):
    parsed = parse_money(text)
    assert not parsed.error and parsed.money
    assert (parsed.money.minimum, parsed.money.maximum) == (minimum, maximum)


@pytest.mark.parametrize(
    "text",
    [
        "not at most ₹180",
        "don't want under ₹180",
        "180 to 250",
        "₹250 to ₹180",
    ],
)
def test_review_ambiguous_negation_or_unmarked_range_clarifies(text):
    assert parse_money(text).error


@pytest.mark.parametrize(
    "text",
    [
        "show me 1,000 vada pav",
        "show me 1,00 vada pav",
        "show me 1, 000 vada pav",
        "show me १,००० vada pav",
        "show me 1_000 vada pav",
        "show me 1 000 vada pav",
        "order 1,00 vada pav",
    ],
)
def test_review_invalid_grouped_browse_quantity(text):
    result = parse_browse_quantity(text)
    assert result.explicit and result.error and result.quantity is None


@pytest.mark.parametrize(
    "text",
    [
        "under ₹250 but max fifty",
        "under ₹250 but cap it at fifty",
        "under 500 but max fifty",
        "under ₹250 but max 50.5.2",
        "under 250 and fifty se kam",
        "max fifty",
        "cap it at fifty",
        "under ₹250 but maximum",
        "under ₹250 and not at most fifty",
    ],
)
def test_residual_comparator_is_fail_closed(text):
    assert parse_money(text).error and parse_money(text).money is None


@pytest.mark.parametrize(
    ("text", "maximum"),
    [
        ("under ₹250 and within 30 minutes", 249),
        ("under ₹250 but no more than 30 mins", 249),
        ("under ₹250 with rating at least 4.8", 249),
        ("under ₹250 but max spice 2", 249),
        ("under ₹250 and max 2 items", 249),
        ("under ₹250 and within thirty minutes", 249),
        ("within my remaining ₹27", 27),
        ("under ₹250 budget", 249),
        ("budget ₹250", 250),
        ("price range 180 to 250", 250),
    ],
)
def test_residual_non_money_slots_and_scope_labels_remain_usable(text, maximum):
    parsed = parse_money(text)
    assert not parsed.error and parsed.money and parsed.money.maximum == maximum, parsed


def test_explicit_remaining_scope_without_amount_uses_remaining_cart_budget():
    parsed = parse_money("Show something within my remaining budget")
    assert parsed.money == MoneyRange(scope="remaining") and not parsed.error
    assert parse_money("remaining budget of fifty").error


@pytest.mark.parametrize(
    "text",
    [
        "under 250 but maxfifty",
        "under 250 but <fifty",
        "under 250 but cap50",
        "under 250 but max 50/100",
        "under 250 but max 50 / 100",
        "under ₹250 but max ½",
    ],
)
def test_attached_and_fraction_caps_do_not_silently_widen(text):
    assert parse_money(text).error and parse_money(text).money is None


def test_fraction_in_dish_name_is_not_a_price_clause():
    parsed = parse_money("Show 50/50 cake under ₹250")
    assert not parsed.error and parsed.money.maximum == 249


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("No more than ₹250", "at most ₹250"),
        ("Show desserts no more than 250", "Show desserts at most 250"),
        (
            "under ₹250 but no more than twenty-five",
            "under ₹250 but at most twenty-five",
        ),
        ("no less than ₹180 and no dairy", "at least ₹180 and no dairy"),
        (
            "no dairy, show desserts no more than ₹250",
            "no dairy, show desserts at most ₹250",
        ),
        ("no more than two peanuts", "no more than two peanuts"),
        ("no more than 2 servings of cashews", "no more than 2 servings of cashews"),
        ("no more than cashews", "no more than cashews"),
        ("no more than two and peanuts", "no more than two and peanuts"),
        (
            "no more than two per serving of cashews",
            "no more than two per serving of cashews",
        ),
        ("no more than two for peanuts", "no more than two for peanuts"),
        ("No peanuts, desserts no more than ₹250", "No peanuts; desserts at most ₹250"),
        ("No peanuts and sweets under ₹250", "No peanuts and sweets under ₹250"),
        ("no peanuts, no dessert", "no peanuts, no dessert"),
        ("no peanuts, cashews under ₹250", "no peanuts, cashews under ₹250"),
        ("no more than 30 minutes", "at most 30 minutes"),
        ("no cashews", "no cashews"),
    ],
)
def test_price_comparator_food_disambiguation_keeps_actual_food_text(text, expected):
    from genie.money import neutralize_price_comparators_for_food

    assert neutralize_price_comparators_for_food(text) == expected
