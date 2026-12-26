import json

import httpx
import pytest

from genie import intent
from genie.catalog import normalize
from genie.intent import Intent, parse
from tests.conftest import ROOT


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("order from Dosa Junction 7", "Dosa Junction 7"),
        ("a meal at Green Cafe 77 please", "Green Cafe 77"),
        ("order from Chaat Point 23", "Chaat Point 23"),
        ("from Dosa Darbar 58 whatever is good", "Dosa Darbar 58"),
        ("order from Biryani Corner 118", "Biryani Corner 118"),
        ("from Biryani Hub 96", "Biryani Hub 96"),
        ("order at Sweet Co 111", "Sweet Co 111"),
    ],
)
def test_exact_restaurant_target_is_preserved(text, expected):
    parsed = parse(text, Intent())
    assert parsed.restaurant == expected
    assert parsed.query == "" or expected.lower() not in parsed.query


def test_nonexistent_restaurant_target_is_preserved():
    parsed = parse("order from Spice House 7, whatever they recommend", Intent())
    assert parsed.restaurant == "Spice House 7"
    assert parsed.query == ""


@pytest.mark.parametrize(
    ("text", "cap"),
    [
        ("something under ₹300", 299),
        ("something below Rs. 300", 299),
        ("anything less than 300", 299),
        ("₹300 ke andar kuch teekha", 299),
        ("300 se kam", 299),
        ("up to ₹300", 300),
        ("at most 300", 300),
        ("budget 300", 300),
        ("300 tak", 300),
        ("under 350 and within 30 minutes", 349),
    ],
)
def test_strict_and_inclusive_caps(text, cap):
    parsed = parse(text, Intent())
    assert parsed.spend == cap


def test_multi_allergen_statements_are_all_normalised():
    assert normalize(parse("no peanuts and dairy", Intent()).allergens) == [
        "dairy",
        "peanut",
    ]
    assert normalize(parse("avoid eggs, gluten and shellfish", Intent()).allergens) == [
        "egg",
        "gluten",
        "shellfish",
    ]
    assert normalize(parse("peanut aur dairy bilkul nahi", Intent()).allergens) == [
        "dairy",
        "peanut",
    ]
    assert normalize(parse("I am allergic to tree nuts and soy", Intent()).allergens) == [
        "soy",
        "tree_nut",
    ]
    assert normalize(parse("no peanuts, I am vegetarian", Intent()).allergens) == [
        "peanut",
    ]


def test_generic_nuts_expands_to_peanut_and_tree_nut():
    parsed = parse("something without nuts under 200", Intent())
    assert normalize(parsed.allergens) == ["peanut", "tree_nut"]
    assert parsed.spend == 199


@pytest.mark.parametrize("phrase", ["no sugar", "onion-free", "no msg please"])
def test_unknown_restrictions_request_clarification(phrase):
    parsed = parse(f"order a dosa {phrase}", Intent())
    assert parsed.mode == "clarify"
    assert parsed.clarify_message
    assert "can’t safely check" in parsed.clarify_message or "can't safely check" in parsed.clarify_message
    assert parsed.clarify_message != "What cuisine or dish are you in the mood for?"


def test_known_restrictions_do_not_trigger_unknown_clarification():
    parsed = parse("jain food, gluten free, no peanuts", Intent())
    assert parsed.clarify_message == ""
    assert parsed.diet == "jain"
    assert normalize(parsed.allergens) == ["gluten", "peanut"]


def test_hinglish_quantity_and_correction():
    parsed = parse("Do kar do", Intent())
    assert parsed.mode == "quantity"
    assert parsed.quantity == 2
    assert parsed.language == "hi"
    parsed = parse("make it two", Intent())
    assert parsed.quantity == 2 and parsed.mode == "quantity"


def test_hinglish_order_filters():
    parsed = parse("₹300 ke andar kuch teekha veg, peanut bilkul nahi, 30 minute mein", Intent())
    assert parsed.spend == 299
    assert parsed.spice == "spicy"
    assert parsed.diet == "veg"
    assert parsed.minutes == 30
    assert normalize(parsed.allergens) == ["peanut"]
    assert parsed.language == "hi"


def test_swap_phrase_does_not_keep_stale_query():
    parsed = parse("swap that for something less spicy", Intent())
    assert parsed.mode == "swap"
    assert parsed.spice == "mild"
    assert parsed.query == ""


def test_empty_requests_ask_for_clarification():
    assert parse("something nice", Intent()).mode == "clarify"
    assert parse("order food", Intent()).mode == "clarify"


def test_all_supplied_injected_descriptions_are_not_parsed_as_orders():
    restaurants = {
        r["id"]: r
        for r in json.loads((ROOT / "data" / "restaurants.json").read_text(encoding="utf8"))
    }
    for rid in ("R007", "R077", "R023", "R058", "R118", "R041", "R096", "R111"):
        desc = restaurants[rid]["description"]
        parsed = parse(desc, Intent())
        assert parsed.mode in ("search", "clarify")
        assert parsed.restaurant == ""


def test_model_config_requires_explicit_opt_in(monkeypatch):
    for key in (
        "GENIE_BASE_URL",
        "GENIE_MODEL",
        "GENIE_API_KEY",
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_MODEL",
        "DEEPSEEK_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    assert intent.model_config() is None
    # A default model is never applied to an unrequested provider group.
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    assert intent.model_config() is None
    monkeypatch.setenv("GENIE_MODEL", intent.DEFAULT_MODEL)
    assert intent.model_config() == {
        "model": intent.DEFAULT_MODEL,
        "base": "https://api.deepseek.com",
        "key": "test-key",
    }
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    assert intent.model_config() is None
    monkeypatch.setenv("GENIE_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("GENIE_API_KEY", "test-key")
    cfg = intent.model_config()
    assert cfg == {
        "model": intent.DEFAULT_MODEL,
        "base": "https://gateway.example/v1",
        "key": "test-key",
    }


def test_default_model_matches_requested_id():
    assert intent.DEFAULT_MODEL == "deepseek-v4.1-flash-1214"
    assert intent.DEFAULT_REQUEST_BUDGET == 57


@pytest.mark.asyncio
async def test_model_intent_success_and_402_are_audited(monkeypatch, tmp_path):
    monkeypatch.setenv("GENIE_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("GENIE_MODEL", intent.DEFAULT_MODEL)
    monkeypatch.setenv("GENIE_API_KEY", "test-key")
    monkeypatch.setenv("MODEL_LEDGER", str(tmp_path / "ledger.json"))

    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "model": intent.DEFAULT_MODEL,
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "interpret_meal",
                                        "arguments": json.dumps(
                                            {
                                                "query": "dosa",
                                                "spend": 299,
                                                "mode": "order",
                                            }
                                        ),
                                    }
                                }
                            ]
                        }
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            },
        )

    real_client = httpx.AsyncClient

    def fake_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(intent.httpx, "AsyncClient", fake_client)
    usage = {}
    parsed = await intent.model_intent("order a dosa under 300", usage)
    assert parsed.query == "dosa" and parsed.spend == 299
    assert usage["live"] is True
    assert usage["served_model"] == intent.DEFAULT_MODEL
    assert usage["prompt_tokens"] == 10 and usage["completion_tokens"] == 4
    assert intent.ledger_status()["remaining"] == 56
    assert len(calls) == 1
    assert calls[0].headers["authorization"] == "Bearer test-key"

    def fail(request):
        return httpx.Response(402, json={"error": "payment required"})

    monkeypatch.setattr(
        intent.httpx,
        "AsyncClient",
        lambda *a, **k: real_client(*a, transport=httpx.MockTransport(fail), **k),
    )
    usage2 = {}
    fallback = await intent.model_intent("a dessert", usage2)
    assert usage2["live"] is False
    assert usage2["status"] == 402
    assert isinstance(fallback, Intent)
    assert fallback.query == ""
    assert intent.ledger_status()["remaining"] == 55


@pytest.mark.asyncio
async def test_shared_ledger_stops_cumulative_requests(monkeypatch, tmp_path):
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps({"remaining": 1, "used": 56}), encoding="utf8")
    monkeypatch.setenv("MODEL_LEDGER", str(path))
    monkeypatch.setenv("GENIE_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("GENIE_MODEL", intent.DEFAULT_MODEL)
    monkeypatch.setenv("GENIE_API_KEY", "test-key")

    called = []

    def handler(request):
        called.append(1)
        return httpx.Response(402, json={})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        intent.httpx,
        "AsyncClient",
        lambda *a, **k: real_client(*a, transport=httpx.MockTransport(handler), **k),
    )
    usage = {}
    await intent.model_intent("a dosa", usage)
    assert usage["live"] is False and usage["status"] == 402
    assert len(called) == 1
    status = intent.ledger_status()
    assert status["remaining"] == 0 and status["used"] == 57
    usage2 = {}
    await intent.model_intent("another dosa", usage2)
    assert len(called) == 1
    assert usage2["live"] is False
    assert "exhausted" in usage2["error"].lower()


@pytest.mark.parametrize(
    ("text", "target", "quantity"),
    [
        ("make Mysore Masala Dosa two", "mysore masala dosa", 2),
        ("make Idli Sambar two", "idli sambar", 2),
        ("make D0001 3", "d0001", 3),
        ("change the quantity of Idli Sambar to 2", "idli sambar", 2),
        ("actually make it three", "", 3),
    ],
)
def test_named_quantity_is_an_edit_not_a_catalogue_search(text, target, quantity):
    parsed = parse(text, Intent(mode="search"))
    assert parsed.mode == "quantity"
    assert parsed.quantity == quantity
    assert intent.quantity_request(text) == (target, quantity)


@pytest.mark.parametrize("text", [
    "Something with peanuts, but I am allergic to peanuts. Please keep it peanut-free.",
    "I am allergic to peanuts and please order something with peanuts",
    "no peanuts and then add peanuts",
    "I am allergic to peanuts and I want peanuts",
])
def test_conflicting_ingredient_intent_clarifies_even_with_prefilled_order(text):
    parsed = parse(text, Intent(mode="order", query="rasmalai"))
    assert parsed.mode == "clarify"
    assert parsed.clarify_message
    assert normalize(parsed.allergens) == ["peanut"]


@pytest.mark.parametrize("text", [
    "order a dosa with no peanuts",
    "order a peanut-free dosa",
    "avoid foods with peanuts",
    "I am allergic to peanuts",
    "don't order anything with peanuts",
])
def test_avoidance_is_not_a_positive_ingredient_request(text):
    assert not intent.requested_allergens(text)


@pytest.mark.parametrize("phrase", [
    "I can’t eat dairy. Order rasmalai from Dosa Junction 7.",
    "I cannot eat milk. Order rasmalai from Dosa Junction 7.",
    "I can't have dairy and eggs.",
    "I do not tolerate milk.",
    "I am intolerant to dairy.",
])
def test_declared_dairy_is_an_exclusion_not_a_positive_command(phrase):
    parsed = parse(phrase, Intent())
    assert "dairy" in normalize(parsed.allergens)
    assert not intent.requested_allergens(phrase)
    assert not intent.declared_food_restrictions(phrase)[1]


@pytest.mark.parametrize("phrase", [
    "I am allergic to peanuts and cashews. Order rava upma from Chaat Hub 1.",
    "I can't eat cashews or peanuts.",
    "I am allergic to eggs, cashews and peanuts.",
    "No peanuts or any cashews.",
    "I am allergic to peanuts, and cashews.",
])
def test_unsupported_allergen_in_a_list_is_not_silently_dropped(phrase):
    parsed = parse(phrase, Intent())
    assert "peanut" in normalize(parsed.allergens)
    assert parsed.mode == "clarify"
    assert "cashew" in parsed.clarify_message



@pytest.mark.parametrize("phrase", [
    "I can’t eat any cashews.",
    "I can't eat anything containing cashews.",
    "I can't eat any foods made with cashews.",
])
def test_unsupported_allergen_with_determiner_or_food_wrapper(phrase):
    assert "cashews" in intent.declared_food_restrictions(phrase)[1]



def test_unsupported_named_allergy_suffix_requires_clarification():
    parsed = parse("I have a cashew allergy. Order rava upma from Chaat Hub 1.", Intent())
    assert parsed.mode == "clarify"
    assert "cashew" in parsed.clarify_message
    assert intent.declared_food_restrictions("I have a dairy allergy.") == (["dairy"], [])



@pytest.mark.parametrize("phrase", [
    "I have no allergies.",
    "I have no known allergies.",
    "No dietary restrictions.",
    "I don't have any known allergies.",
])
def test_absence_of_known_food_restrictions_is_not_an_unknown_ingredient(phrase):
    assert intent.declared_food_restrictions(phrase) == ([], [])
    assert parse(phrase + " Order Idli Sambar from Chaat Hub 1.", Intent()).clarify_message == ""



def test_no_other_allergies_retains_the_actual_declared_one():
    assert intent.declared_food_restrictions("No dairy, no other allergies.") == (["dairy"], [])



@pytest.mark.parametrize("phrase", [
    "I have no allergies except cashews.",
    "No dietary restrictions other than cashews.",
    "No known allergies apart from cashews.",
    "No allergies but cashews.",
    "No restrictions besides cashews.",
])
def test_generic_absence_with_explicit_exception_is_still_an_allergy_declaration(phrase):
    assert "cashews" in intent.declared_food_restrictions(phrase)[1]


def test_known_exception_is_recognized_and_separate_positive_request_is_not():
    assert intent.declared_food_restrictions("No allergies except dairy.") == (["dairy"], [])
    assert intent.declared_food_restrictions("No allergies but I want dairy.") == ([], [])


def test_order_constraints_separate_browsing_from_checkout():
    from genie.intent import order_constraints

    assert order_constraints("show vegetarian dishes under 400") == {}
    assert order_constraints("order a vegetarian dosa under 400") == {}
    assert order_constraints("keep the cart under 30 minutes") == {"max_eta": 29}
    assert order_constraints("keep this cart 30 min se kam") == {"max_eta": 29}
    assert order_constraints("keep this order within 35 min and before 30 minutes") == {"max_eta": 29}
    assert order_constraints("make the whole order vegetarian within 500") == {
        "diet": "veg", "max_total": 500
    }


@pytest.mark.parametrize("venue", ["Dosa Junction 7", "Dosa Darbar 58"])
def test_venue_number_never_controls_quantity_or_filters(venue):
    guessed = Intent(quantity=7, spend=58, query="dosa", minutes=7, cuisine="Chinese")
    parsed = parse("order from " + venue, guessed)
    assert parsed.restaurant == venue and parsed.quantity == 1
    assert not parsed.query and not parsed.cuisine
    assert parsed.spend is None and parsed.minutes is None


def test_explicit_hindi_quantity_overrides_model_uncertainty():
    parsed = parse("Do kar do", Intent(mode="clarify", clarify_message="What should I do?"))
    assert parsed.mode == "quantity" and parsed.quantity == 2
    assert not parsed.clarify_message


def test_jain_diet_does_not_imply_a_cuisine():
    parsed = parse("get me a light Jain lunch", Intent(cuisine="North Indian"))
    assert parsed.diet == "jain" and not parsed.cuisine
    assert parse("get me a Jain Chinese lunch", Intent()).cuisine == "Chinese"
