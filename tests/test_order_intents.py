"""Literal command and read-target boundaries; no model can authorize cancel."""

import pytest

from genie.order_intents import parse_order_request


@pytest.mark.parametrize(
    "prompt",
    [
        "cancel my order if it is late",
        "cancel my order?",
        "cancel my order? I am just asking whether I can",
        "cancel my order, actually don't cancel",
        "cancel my order not yet",
        "cancel order tracking",
        "cancel my ordering",
        "can I cancel my order?",
        "could you cancel my order if needed",
        "don't cancel my order",
        "never cancel my order",
        "cancel order #MIXEDabc-123 and #other",
        "cancel my order and add dosa",
        "cancel my order tomorrow",
        "cancel my order from an invisible restaurant",
        "cancel my order #",
        "cancel order #unknown/extra",
        "mera order cancel mat karna",
        "mera order cancel kar do agar late ho",
        "मेरा ऑर्डर रद्द मत करना",
        "मेरा ऑर्डर रद्द कर दो अगर देर हो",
        "मेरा ऑर्डर रद्द कर दो?",
    ],
)
def test_cancellation_negative_expressions_never_become_write(prompt):
    parsed = parse_order_request(prompt, context=True)
    assert parsed is not None and parsed.operation == "clarify"


@pytest.mark.parametrize(
    "prompt,target,identifier",
    [
        ("cancel my order", "current", None),
        ("please cancel my order", "current", None),
        ("cancel my last order", "latest", None),
        ("cancel this order", "focus", None),
        ("cancel order #Xy_Z-123", "id", "Xy_Z-123"),
        ("CANCEL ORDER ID Xy_Z-123", "id", "Xy_Z-123"),
        ("mera order cancel kar do", "current", None),
        ("मेरा ऑर्डर रद्द कर दो", "current", None),
    ],
)
def test_explicit_cancel_commands_have_precise_target(prompt, target, identifier):
    parsed = parse_order_request(prompt)
    assert parsed.operation == "cancel"
    assert (parsed.target, parsed.value) == (target, identifier)


@pytest.mark.parametrize(
    "prompt",
    [
        "order something spicy under 300 that arrives in 30 minutes",
        "order something spicy under 300 that arrives in 30 minutes, no peanuts",
        "order gulab jamun",
        "add 2 gulab jamun",
        "show me my favorite order",
        "show my last order",
        "show my usual order",
        "what did I order last time",
        "show foods under 300",
        "cancel checkout",
        "how long will it take?",
        "for the gulab jamun",
        "yes",
    ],
)
def test_other_workflows_are_not_order_tracking_without_context(prompt):
    assert parse_order_request(prompt) is None


def test_read_order_id_not_casefolded_and_focus_needs_context():
    assert parse_order_request("track order #xY_Z-123").value == "xY_Z-123"
    assert (
        parse_order_request("where is my order AbCdEfGhIjKlMnOpQrStUvWx?").value
        == "AbCdEfGhIjKlMnOpQrStUvWx"
    )
    assert parse_order_request("for the gulab jamun", context=True).target == "dish"
    assert parse_order_request("how long will it take?", context=True).target == "focus"
    assert parse_order_request("track my last order", context=True).target == "latest"
    assert parse_order_request("track order #A #B").target == "invalid"


@pytest.mark.parametrize(
    "prompt",
    [
        "don't track my order",
        "do not show my order status",
        "mera order status mat batao",
        "मेरा ऑर्डर स्टेटस मत बताओ",
    ],
)
def test_negative_read_request_is_not_tracking(prompt):
    assert parse_order_request(prompt).operation == "decline"


@pytest.mark.parametrize(
    "prompt", ["is my order not ready?", "mera order ready nahi hua kya?"]
)
def test_negative_status_question_still_reads(prompt):
    assert parse_order_request(prompt).operation == "track"


def test_relative_explicit_reference_preserves_both_constraints():
    for prompt, qualifier in [
        ("cancel my latest order #Xy_Z-123", "latest"),
        ("cancel my last order #Xy_Z-123", "latest"),
        ("cancel this order #Xy_Z-123", "focus"),
        ("cancel that order #Xy_Z-123", "focus"),
    ]:
        parsed = parse_order_request(prompt)
        assert parsed.operation == "cancel"
        assert (parsed.target, parsed.value, parsed.qualifier) == (
            "id",
            "Xy_Z-123",
            qualifier,
        )
    assert (
        parse_order_request("cancel this last order #Xy_Z-123").operation == "clarify"
    )
    assert parse_order_request("cancel my previous order").operation == "clarify"
