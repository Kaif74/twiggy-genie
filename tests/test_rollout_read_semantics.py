"""Read-plan semantics and independent catalogue eligibility checks.

Use only synthetic profiles, the pinned catalogue, and local HTTP/MCP. The
P6 command is inert: this test validates the *plan* separately from the actual
legacy graph results; it never dispatches a new-engine read or write.
"""
from __future__ import annotations

import copy
import socket
from uuid import uuid4

import pytest

from genie import app as app_mod
from genie import chat_replay as replay
from genie import db as d
from genie import intent, quota
from genie.state_resolver import resolve_state
from genie.turn_context import build_turn_context
from genie.turn_reads import prepare_read_turn
from tests import turn_p2_fixtures as p
from tests.test_api_mcp import web_user
from tests.test_contextual_replies import chat
from tests.turn_behavioral_proposals import (
    candidate_semantic_checks,
    corrected_browse_proposal,
)


def _upper(value, quote):
    return p.set_patch({"maximum": value, "maximum_inclusive": False}, quote, "money")


def _range(quote):
    return p.set_patch({"minimum": 180, "minimum_inclusive": False, "maximum": 250,
                        "maximum_inclusive": False}, quote, "money")


def _admitted(prior=None, memory_enabled=True):
    return build_turn_context(p.snapshot(state={"browse_context": prior} if prior else {},
                                         memory_enabled=memory_enabled))


def _checked(prop, ctx, text):
    before = ctx.model_dump(mode="json")
    result = resolve_state(prop, ctx, text)
    command = prepare_read_turn(result, ctx)
    assert ctx.model_dump(mode="json") == before
    assert command.writes_allowed is False
    return command


@pytest.mark.parametrize("language,expected", [("en", "en"), ("hi", "hi"), ("mixed", "hi"), ("und", "hi")])
def test_read_language_projection_preserves_all_inherited_constraints(language, expected):
    before = p.browse_raw(cuisine="Desserts", language="hi", spend=249,
                          money={"minimum": 181, "maximum": 249, "scope": "total"},
                          excluded_dish="biryani", min_dish_rating=4.5,
                          diet="veg", minutes=60, provenance={"cuisine": "explicit"})
    ctx = _admitted(before, memory_enabled=False)
    # A change of language is not a new search or a profile-memory action.
    text = "under 230"
    prop = p.proposal(p.refine_act({
        "money": p.set_patch({"minimum": 181, "maximum": 230, "maximum_inclusive": False},
                             text, "money"),
    }, quote=text), language=language)
    command = _checked(prop, ctx, text)
    assert command.kind == "read_plan", command
    payload = command.legacy_browse_task()
    assert payload["language"] == expected
    assert payload["cuisine"] == "Desserts"
    assert payload["excluded_dish"] == "biryani"
    assert payload["min_dish_rating"] == 4.5
    assert payload["diet"] == "veg"
    assert payload["minutes"] == 60
    assert payload["money"] == {"minimum": 181, "maximum": 229, "scope": "total"}


def test_mock_exclusion_does_not_silently_become_broad_availability():
    text = "No biryani, any other food under 200?"
    ctx = _admitted(p.browse_raw(query="biryani", spend=99))
    wrong = p.proposal(p.browse_act(p.broad_subject(), {"money": _upper(200, "under 200")}, quote=text))
    command = _checked(wrong, ctx, text)
    assert command.kind in ("clarify", "reject") and command.browse is None
    supported = corrected_browse_proposal("rejection_echo", 1, text)
    resolution = resolve_state(supported, ctx, text)
    command = prepare_read_turn(resolution, ctx)
    assert command.kind == "clarify" and command.browse is None
    assert command.writes_allowed is False
    # The current resolver retains the exact exclusion and strict upper
    # bound as a latent read plan, but the P6 projection still refuses to
    # execute it. Representation alone is not executable read authority.
    latent = resolution.decision.browse
    assert resolution.decision.kind == "read_plan" and latent is not None
    assert latent.excluded_dish == "biryani" and latent.query == "" and latent.cuisine == ""
    assert latent.money is not None and latent.money.scope == "total"
    assert latent.money.minimum is None and latent.money.maximum == 200
    assert latent.money.maximum_inclusive is False
    checks = candidate_semantic_checks("rejection_echo", 1, text, resolution.decision)
    assert checks == [{"check": "typed_no_exclusion_widening", "passed": True},
                      {"check": "typed_excluded_dish_goal", "passed": True},
                      {"check": "typed_strict_total_upper", "passed": True}]


@pytest.mark.parametrize("text", ["Hi, show sweet and dosa", "Hi, don't show desserts", "Hi, show dessert no peanuts", "Hi, show chicken"])
def test_salutation_does_not_remove_conflicting_polarity_policy_or_subject(text):
    prop = p.proposal(p.browse_act(p.category_subject("Desserts"), quote=text))
    assert _checked(prop, _admitted(), text).kind in ("clarify", "reject")


@pytest.fixture
def network_guards(monkeypatch):
    counters = {"network": 0, "quota": 0}
    def deny(which):
        def unexpected(*args, **kwargs):
            counters[which] += 1
            raise AssertionError(f"Unexpected {which} call")
        return unexpected
    monkeypatch.setattr(socket, "getaddrinfo", deny("network"))
    monkeypatch.setattr(socket, "create_connection", deny("network"))
    monkeypatch.setattr(intent, "reserve_model_request", deny("quota"))
    monkeypatch.setattr(quota, "reserve_chat_request", deny("quota"))
    yield
    assert counters == {"network": 0, "quota": 0}


def _actual(raw):
    """Read the isolated actual persisted graph state, no internal write."""
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
        chat_row = db.get(d.Chat, replay.scope_key(uid, uid, None))
        cart = db.get(d.Cart, uid)
        lines = db.scalars(d.select(d.Line).where(d.Line.cart == uid)).all()
        orders = db.scalars(d.select(d.Order).where(d.Order.owner == uid)).all()
        reqs = db.scalars(d.select(d.ChatRequest).where(d.ChatRequest.owner == uid)).all()
        receipts = db.scalars(d.select(d.ChatActionReceipt).where(
            d.ChatActionReceipt.request.in_([row.id for row in reqs]))).all()
        return (copy.deepcopy(chat_row.state.get("browse_context")) if chat_row else None,
                cart.revision, len(lines), len(orders), len(receipts))


def _eligible_desserts(low, high):
    with d.transaction(False) as db:
        open_ids = set(db.scalars(d.select(d.Restaurant.id).where(d.Restaurant.is_open.is_(True))))
    return {did for did, dish in d.DISH.items()
            if d.REST[dish["restaurant_id"]]["city"] == "Bengaluru"
            and d.REST[dish["restaurant_id"]]["cuisine"] == "Desserts"
            and dish["restaurant_id"] in open_ids and dish["veg_type"] == "veg"
            and low <= dish["price"] <= high}


@pytest.mark.asyncio
@pytest.mark.parametrize("first,first_quote,second,language,reply_language", [
    ("show desserts under 180", "under 180", "over 180 and under 250", "en", "en"),
    ("Hi, kuch meetha hai kya 180 ke under", "180 ke under", "Badhiya hai, kya 250 se neeche aur 180 se uper", "mixed", "hi"),
    ("कुछ मीठा १८० से नीचे", "१८० से नीचे", "१८० से ऊपर और २५० से नीचे", "hi", "hi"),
])
async def test_actual_dessert_range_and_inert_read_gate_are_both_constrained(client, network_guards, first, first_quote, second, language, reply_language):
    raw, _ = web_user(city="Bengaluru", diet="veg", budget=500)
    first_proposal = p.proposal(p.browse_act(p.category_subject("Desserts"),
                             {"money": _upper(180, first_quote)}, quote=first), language=language)
    second_proposal = p.proposal(p.refine_act({"money": _range(second)}, quote=second), language=language)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        for text, proposal, lo, hi in ((first, first_proposal, 0, 179), (second, second_proposal, 181, 249)):
            prior, rev, lines, orders, receipts = _actual(raw)
            command = _checked(proposal, _admitted(prior), text)
            assert command.kind == "read_plan", command
            payload = command.legacy_browse_task()
            assert (payload["query"], payload["cuisine"], payload["language"]) == ("", "Desserts", reply_language)
            assert payload["money"] == {"minimum": lo or None, "maximum": hi, "scope": "total"}
            eligible = _eligible_desserts(lo, hi)
            assert eligible, (lo, hi)
            actual = await chat(client, raw, text, uuid4().hex)
            assert actual["kind"] == "options" and actual["options"], actual
            assert all(row["id"] in eligible for row in actual["options"])
            frame, rev2, lines2, orders2, receipts2 = _actual(raw)
            assert (frame["cuisine"], frame["language"], frame["money"]["minimum"], frame["money"]["maximum"]) == ("Desserts", reply_language, lo or None, hi)
            assert (rev, lines, orders, receipts) == (rev2, lines2, orders2, receipts2) == (0, 0, 0, 0)


@pytest.mark.asyncio
async def test_actual_drink_unavailability_and_dish_exclusion_are_not_claimed_by_mock(client, network_guards):
    raw, _ = web_user(city="Delhi", diet="veg", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        text = "under 100 kuch peene ko hai kya?"
        proposal = corrected_browse_proposal("topic_chain", 1, text)
        ctx = _admitted()
        candidate = resolve_state(proposal, ctx, text)
        command = prepare_read_turn(candidate, ctx)
        assert command.kind == "read_plan" and command.browse.query == "beverage"
        assert command.browse.cuisine == "" and not command.writes_allowed
        checks = candidate_semantic_checks("topic_chain", 1, text, candidate.decision)
        assert {"check": "typed_unavailable_topic_goal", "passed": False} in checks
        # Actual catalogue is authoritative; a typed positive topic does not
        # imply availability. No unrelated options or mutations are permitted.
        actual = await chat(client, raw, text, uuid4().hex)
        assert actual["kind"] == "no_match" and not actual.get("options")
        frame, *effect = _actual(raw)
        assert frame["query"] == "beverage" and frame["topic_status"] == "unavailable"
        assert effect == [0, 0, 0, 0]
        text = "No biryani, any other food under 200?"
        proposal = corrected_browse_proposal("rejection_echo", 1, text)
        command = _checked(proposal, _admitted(frame), text)
        assert command.kind == "clarify"
        actual = await chat(client, raw, text, uuid4().hex)
        assert actual["kind"] == "options" and actual["options"]
        assert all("biryani" not in d.DISH[row["id"]]["name"].casefold() and
                   d.DISH[row["id"]]["price"] < 200 for row in actual["options"])
        frame, *effect = _actual(raw)
        assert frame["excluded_dish"] == "biryani" and effect == [0, 0, 0, 0]


def test_candidate_semantic_oracle_detects_food_price_and_language_independently():
    text = "show desserts under 250"
    prop = corrected_browse_proposal("dessert_range", 0, text)
    assert prop.acts[0].subject.kind == "category"
    decision = resolve_state(prop, _admitted(), text).decision
    base = candidate_semantic_checks("dessert_range", 0, text, decision)
    assert len(base) == 3 and all(item["passed"] for item in base)
    for field, value, failure in [
        ("cuisine", "Street Food", "typed_exact_food_topic"),
        ("language", "hi", "typed_reply_language"),
        ("money", decision.browse.money.model_copy(update={"maximum_inclusive": True}), "typed_strict_total_upper"),
    ]:
        changed = decision.model_copy(update={"browse": decision.browse.model_copy(update={field: value})})
        checks = candidate_semantic_checks("dessert_range", 0, text, changed)
        assert [item["check"] for item in checks if not item["passed"]] == [failure]


@pytest.mark.asyncio
async def test_numeric_composition_fixture_is_a_refinement_not_a_new_broad_read(client, network_guards):
    from genie.catalog import travel

    raw, _ = web_user(city="Delhi", diet="veg", budget=500)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        first = await chat(client, raw, "show me desserts under 250", uuid4().hex)
        assert first["kind"] == "options"
        prior, *effect_before = _actual(raw)
        text = "what food under 200 with at least 4.5 rating and within 60 minutes"
        prop = corrected_browse_proposal("numeric_composition", 1, text)
        ctx = _admitted(prior)
        decision = resolve_state(prop, ctx, text).decision
        checks = candidate_semantic_checks("numeric_composition", 1, text, decision)
        assert len(checks) == 5 and all(item["passed"] for item in checks)
        command = _checked(prop, ctx, text)
        assert command.kind == "read_plan"
        payload = command.legacy_browse_task()
        assert payload["cuisine"] == "Desserts" and payload["query"] == ""
        assert payload["money"]["maximum"] == 199
        assert payload["min_dish_rating"] == 4.5 and payload["minutes"] == 60
        with d.transaction(False) as db:
            profile = d.identify(db, raw).profile
            opened = set(db.scalars(d.select(d.Restaurant.id).where(d.Restaurant.is_open.is_(True))))
        eligible = {did for did, dish in d.DISH.items()
                    if d.REST[dish["restaurant_id"]]["city"] == "Delhi"
                    and d.REST[dish["restaurant_id"]]["cuisine"] == "Desserts"
                    and dish["restaurant_id"] in opened and dish["veg_type"] == "veg"
                    and dish["price"] < 200 and dish["rating"] >= 4.5
                    and dish["prep_minutes"] + travel(profile, d.REST[dish["restaurant_id"]]) <= 60}
        assert eligible
        actual = await chat(client, raw, text, uuid4().hex)
        assert actual["kind"] == "options" and actual["options"]
        assert all(row["id"] in eligible for row in actual["options"])
        frame, *effect_after = _actual(raw)
        assert frame["cuisine"] == "Desserts" and frame["money"]["maximum"] == 199
        assert frame["min_dish_rating"] == 4.5 and frame["minutes"] == 60
        assert effect_before == effect_after == [0, 0, 0, 0]


@pytest.mark.parametrize("text,quote,language", [
    ("Hi, add desserts under 250", "under 250", "en"),
    ("Hi, remove desserts under 250", "under 250", "en"),
    ("Hi, order desserts under 250", "under 250", "en"),
    ("Add desserts under 250", "under 250", "en"),
    ("Hello Genie order desserts under 250", "under 250", "en"),
    ("Hi, I want to add desserts under 250", "under 250", "en"),
    ("Hi, could you please add desserts under 250", "under 250", "en"),
    ("Hi, can you please order desserts under 250", "under 250", "en"),
    ("Hi, I want you to please remove desserts under 250", "under 250", "en"),
    ("Hi, show desserts under 250 and can you please add it", "under 250", "en"),
    ("Hi, I will order desserts under 250", "under 250", "en"),
    ("Hi, let's order desserts under 250", "under 250", "en"),
    ("Hi, get me desserts under 250", "under 250", "en"),
    ("Hi, get me desserts under 250 and show options", "under 250", "en"),
    ("show desserts under 250 and then order them", "under 250", "en"),
    ("show desserts under 250 without adding anything", "under 250", "en"),
    ("Hi, meetha add kar do under 250", "under 250", "mixed"),
    ("Hi, meetha order kar do 250 ke under", "250 ke under", "mixed"),
    ("Hi, isko 2 kardo", None, "mixed"),
    ("नमस्ते, मीठा ऑर्डर कर दो २५० से नीचे", "२५० से नीचे", "hi"),
    ("नमस्ते, मीठा जोड़ दो २५० से नीचे", "२५० से नीचे", "hi"),
    ("नमस्ते, मीठा हटा दो २५० से नीचे", "२५० से नीचे", "hi"),
    ("Hi, clear my cart", None, "en"),
    ("Hi, show my cart", None, "en"),
])
def test_explicit_write_or_cart_action_must_not_become_typed_browse(text, quote, language):
    patches = {"money": _upper(250, quote)} if quote is not None else None
    wrong = p.proposal(p.browse_act(p.category_subject("Desserts"), patches, quote=text), language=language)
    command = _checked(wrong, _admitted(), text)
    assert command.kind in ("clarify", "reject") and command.browse is None, command


@pytest.mark.parametrize("text,quote,language,expected", [
    ("Hello Genie, show desserts under 250", "under 250", "en", "en"),
    ("Hi, kuch meetha dikhao 250 ke under", "250 ke under", "mixed", "hi"),
    ("नमस्ते, कुछ मीठा २५० से नीचे", "२५० से नीचे", "hi", "hi"),
    ("Show desserts under 250 for the whole order", "under 250", "en", "en"),
    ("Get me dessert options under 250", "under 250", "en", "en"),
    ("Could you please get me dessert options under 250", "under 250", "en", "en"),
    ("Show dessert options to add under 250", "under 250", "en", "en"),
])
def test_salutation_and_order_noun_in_a_read_keep_exact_browse(text, quote, language, expected):
    prop = p.proposal(p.browse_act(p.category_subject("Desserts"), {"money": _upper(250, quote)}, quote=text), language=language)
    command = _checked(prop, _admitted(), text)
    assert command.kind == "read_plan", command
    payload = command.legacy_browse_task()
    assert payload["language"] == expected and payload["cuisine"] == "Desserts"
    assert payload["money"]["maximum"] == 249


@pytest.mark.parametrize("text,expected", [
    ("show my usual order", "read_plan"),
    ("show my usual", "read_plan"),
    ("Hi, order my usual", "clarify"),
    ("order my usual", "clarify"),
    ("Hi, can you please order my usual", "clarify"),
    ("Could you please order my usual", "clarify"),
    ("Could you please show my usual order", "read_plan"),
])
def test_owned_history_read_is_distinguished_from_purchase(text, expected):
    prop = p.proposal({"kind": "read_history", "scope": "usual", "evidence": p.ev("usual", "scope")})
    command = _checked(prop, _admitted(), text)
    assert command.kind == expected, command


def test_order_history_noun_remains_an_owned_read():
    text = "order history"
    prop = p.proposal({"kind": "read_history", "scope": "unspecified", "evidence": p.ev(text, "scope")})
    assert _checked(prop, _admitted(), text).kind == "read_plan"


@pytest.mark.parametrize("prefix", [
    "Hi, please do ", "Hi, I want you ", "Hello Genie, could you possibly ",
    "Hi, I ask that you ", "Hi, if you can then ", "Hi, kindly just ",
    "Hi, do ", "Hi, show desserts first then ", "Hi, I think you should ",
    "Hi, show desserts and also ", "Hi, what if you ", "Hi, please now ",
    "Hey, I will need you to ", "Hi, I really really want you to ",
])
@pytest.mark.parametrize("verb", ["add", "remove", "order", "swap", "replace", "buy", "purchase"])
def test_arbitrary_action_prefix_or_embedded_cue_does_not_admit_browse(prefix, verb):
    text = prefix + verb + " desserts under 250"
    wrong = p.proposal(p.browse_act(p.category_subject("Desserts"), {
        "money": _upper(250, "under 250"),
    }, quote=text))
    command = _checked(wrong, _admitted(), text)
    assert command.kind in ("clarify", "reject") and command.browse is None, (text, command)


@pytest.mark.parametrize("text", [
    "show dessert options to add under 250",
    "show dessert options I can add under 250",
    "show dessert options to order under 250",
    "what desserts can I order under 250",
    "Hello, what desserts can I order under 250",
    "show desserts under 250 for whole order",
    "show desserts under 250 for my order",
    "show desserts under 250 for the whole order",
])
def test_lexical_action_guard_keeps_bounded_unambiguous_reads(text):
    prop = p.proposal(p.browse_act(p.category_subject("Desserts"), {
        "money": _upper(250, "under 250"),
    }, quote=text))
    command = _checked(prop, _admitted(), text)
    assert command.kind == "read_plan" and command.legacy_browse_task()["money"]["maximum"] == 249


@pytest.mark.parametrize("text", [
    "Show dessert options to add under 250, please add it",
    "Show desserts under 250 for the whole order and order them",
    "What desserts can I order under 250, then add two",
    "show dessert options I can add under 250 and swap them",
    "show dessert options to order under 250 and remove those",
    "what add desserts can I order under 250",
    "what desserts remove can I order under 250",
])
def test_one_read_exception_never_exempts_a_second_cart_verb(text):
    prop = p.proposal(p.browse_act(p.category_subject("Desserts"), {
        "money": _upper(250, "under 250"),
    }, quote=text))
    assert _checked(prop, _admitted(), text).kind in ("clarify", "reject")


def test_history_noun_exception_does_not_authorize_second_action_or_broad_food_read():
    text = "show my usual order, then please order it"
    prop = p.proposal({"kind": "read_history", "scope": "usual", "evidence": p.ev("usual", "scope")})
    assert _checked(prop, _admitted(), text).kind in ("clarify", "reject")
    text = "show my usual order"
    prop = p.proposal(p.browse_act(p.broad_subject(), quote=text))
    assert _checked(prop, _admitted(), text).kind in ("clarify", "reject")


@pytest.mark.parametrize("spelling", ["favorite", "favourite"])
@pytest.mark.parametrize("phrase,expected", [
    ("show my {word} order", "read_plan"),
    ("Could you please show my {word} order", "read_plan"),
    ("order my {word}", "clarify"),
    ("show my {word} order and order it", "clarify"),
    ("show my {word} order from Meghana's", "clarify"),
    ("show my {word} order at Dosa Junction 7", "clarify"),
])
def test_favorite_order_noun_does_not_authorize_purchase_or_drop_venue(phrase, expected, spelling):
    text = phrase.format(word=spelling)
    prop = p.proposal({"kind": "read_history", "scope": "favorite", "evidence": p.ev(spelling, "scope")})
    command = _checked(prop, _admitted(), text)
    assert command.kind == expected, command
    if expected == "read_plan":
        assert command.browse.history_mode == "favorite"
    else:
        assert command.browse is None


@pytest.mark.asyncio
async def test_actual_favorite_spellings_only_return_owned_delivered_history(client, network_guards):
    from genie.history import history_query
    from tests.test_owned_history import seed

    raw, _ = web_user(city="Bengaluru", diet="veg", budget=1000)
    with d.transaction(False) as db:
        uid = d.identify(db, raw).id
    # Artificial, already-delivered history fixtures; never run a checkout.
    seed(uid, ["D0169"], age=200)
    seed(uid, ["D0769"], age=400)
    async with app_mod.app.router.lifespan_context(app_mod.app):
        for word in ("favorite", "favourite"):
            text = f"show my {word} order"
            assert history_query(text).mode == "favorite"
            prop = p.proposal({"kind": "read_history", "scope": "favorite", "evidence": p.ev(word, "scope")})
            assert _checked(prop, _admitted(), text).kind == "read_plan"
            actual = await chat(client, raw, text, uuid4().hex)
            assert actual["kind"] == "options"
            assert [item["id"] for item in actual["options"]] == ["D0169"]
            _, revision, lines, order_count, receipts = _actual(raw)
            assert (revision, lines, order_count, receipts) == (0, 0, 2, 0)


@pytest.mark.parametrize("word", ["go-to", "go to"])
def test_existing_typed_go_to_history_noun_does_not_admit_purchase(word):
    # The P6 history-mode vocabulary already includes these aliases; this
    # preserves the inert gate's existing semantics, not live legacy support.
    for text, expected in ((f"show my {word} order", "read_plan"),
                           (f"order my {word} order", "clarify")):
        prop = p.proposal({"kind": "read_history", "scope": "usual", "evidence": p.ev(word, "scope")})
        assert _checked(prop, _admitted(), text).kind == expected
