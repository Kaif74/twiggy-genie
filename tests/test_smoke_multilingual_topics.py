"""Actual read-only catalogue checks for Hindi and Hinglish chat subjects."""
from uuid import uuid4

import pytest

from genie import agent
from genie import app as app_mod
from genie.browse import resolve_browse
from genie.intent import Intent
from tests.test_smoke_memory_fixes import actor, no_network_or_orders, snapshot  # noqa: F401
from tests.test_visible_chat_scope import say


@pytest.mark.parametrize("phrase,cap,cuisine,query,exclude", [
    ("kuch sweet ho jaye under 220", 219, "Desserts", None, None),
    ("₹200 mein koi sweet dish", 200, "Desserts", None, None),
    ("गुलाब जामुन २५० के अंदर", 249, None, "Gulab Jamun", None),
    ("मसाला डोसा 300 से कम", 299, None, "Masala Dosa", None),
    ("रसमलाई 250 से कम", 249, None, "Rasmalai", None),
    ("रस मलाई 250 रुपये से कम", 249, None, "Rasmalai", None),
    ("₹200 में कुछ भी चलेगा", 200, None, None, None),
    ("कुछ खाने के लिए दिखाओ 200 से कम", 199, None, None, None),
    ("Mujhe biryani nahi chahiye, dusra kuch under 200", 199, None, None, "biryani"),
    ("biryani nahi, dosa ke options under 300", 299, None, "dosa", "biryani"),
    ("गुलाब जामुन नहीं, रसमलाई 250 से कम", 249, None, "Rasmalai", "Gulab Jamun"),
])
@pytest.mark.parametrize("mode", ["off", "full"])
async def test_multilingual_quantity_free_reads_match_catalogue_and_caps(
    client, monkeypatch, phrase, cap, cuisine, query, exclude, mode,
):
    # A provider proposal may be badly wrong without becoming authority.
    async def bad_model(*args, **kwargs):
        return Intent(mode="order", query="Biryani", spend=9000, quantity=9)
    if mode == "full":
        monkeypatch.setattr(agent, "model_intent", bad_model)
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    raw, uid = actor()
    v = uuid4().hex
    async with app_mod.app.router.lifespan_context(app_mod.app):
        before = snapshot(uid)
        _, answer = await say(client, raw, phrase, v)
        assert answer["kind"] == "options", answer
        assert answer["options"]
        assert all(x["price"] <= cap for x in answer["options"])
        if cuisine:
            assert all(x["cuisine"] == cuisine for x in answer["options"])
        if query:
            assert all(query.casefold() in x["name"].casefold() for x in answer["options"])
        if exclude:
            assert all(exclude.casefold() not in x["name"].casefold() for x in answer["options"])
        assert snapshot(uid) == before
        assert not any(x["name"] in {"add_to_cart", "preview_order", "place_order"} for x in answer["trace"])


@pytest.mark.parametrize("phrase", [
    "रस मलाई और tea", "गुलाब जामुन और रसमलाई", "not गुलाब जामुन", "गुलाब जामुन mat",
    "show sweet potato", "kuch sweet potato fries", "No dessert please",
    "दूसरा कुछ under 200", "kuch sweet ho jaye but no desserts", "गुलाब जामुन, no desserts",
])
async def test_unsupported_or_conflicting_topics_do_not_guess_or_mutate(client, monkeypatch, phrase):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
    async def bad_model(*args, **kwargs):
        return Intent(mode="order", query="Dosa", quantity=9)
    monkeypatch.setattr(agent, "model_intent", bad_model)
    raw, uid = actor()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        before = snapshot(uid)
        r = resolve_browse(None, phrase)
        assert r.kind == "ambiguous", r
        _, answer = await say(client, raw, phrase, uuid4().hex)
        assert answer["kind"] == "clarify", answer
        assert snapshot(uid) == before


@pytest.mark.parametrize("phrase", [
    "Biryani nahi chahiye", "Biryani nahi chahiye and add dosa",
    "Biryani nahi chahiye, dusra kuch under 200 and add dosa",
    "Add a dosa mat karna", "Mujhe dosa nahi chahiye",
])
async def test_alternative_read_keeps_negative_write_guard(client, monkeypatch, phrase):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
    raw, uid = actor()
    async with app_mod.app.router.lifespan_context(app_mod.app):
        before = snapshot(uid)
        _, answer = await say(client, raw, phrase, uuid4().hex)
        assert answer["kind"] != "preview"
        assert snapshot(uid) == before
