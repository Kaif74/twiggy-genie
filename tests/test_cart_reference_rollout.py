"""Actual API regression for current visible-card selection and quantity."""
from uuid import uuid4

import pytest

from genie import app as a
from genie import db as d
from tests.test_api_mcp import web_user
from tests.test_contextual_replies import fake_provider  # noqa: F401
from tests.test_visible_chat_scope import say, snapshot


def raw_actor(city="Bengaluru", budget=1500):
    raw, _ = web_user(city=city, diet="veg", budget=budget)
    with d.transaction(False) as db:
        return raw, d.identify(db, raw).id


async def chat(client, raw, text, view):
    code, response = await say(client, raw, text, view)
    assert code == 200, response
    return response


def read_only(reply):
    assert not {row["name"] for row in reply["trace"]} & {
        "add_to_cart", "preview_order", "place_order", "cancel_order",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("text", [
    "add 2 gulab jamun",
    "add 2 Gulab Jamun (Regular)",
    "add 2 Gulab Jamun (Regular) from Dosa Junction 7",
    "mujhe do Gulab Jamun chahiye",
    "मुझे दो Gulab Jamun चाहिए",
    "add २ Gulab Jamun",
    "add 2 D0169",
])
async def test_visible_gulab_jamun_never_substitutes_unshown_sku_or_cap(
    client, monkeypatch, fake_provider, flag, text,  # noqa: F811
):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", flag)
    if flag == "off":
        monkeypatch.delenv("DEEPSEEK_API_KEY")
    # An unrelated model proposal cannot become cart authority.
    _, proposed, _ = fake_provider
    proposed.update({"mode": "order", "query": "Pani Puri", "quantity": 9})
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        found = await chat(client, raw, "any dessert under 240", view)
        assert [(x["id"], x["price"]) for x in found["options"] if "gulab jamun" in x["name"].casefold()] == [
            ("D0169", 148)
        ]
        before = snapshot(uid, view)
        answer = await chat(client, raw, text, view)
        assert answer["kind"] == "clarify"
        assert "₹148" in answer["text"] and "₹296" in answer["text"]
        assert "limit" in answer["text"]
        read_only(answer)
        after = snapshot(uid, view)
        assert (after["items"], after["cart_revision"], after["rules"]) == (
            before["items"], before["cart_revision"], before["rules"],
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("prompt", [
    "Quinoa Salad (Large) add 2 of these",
    "yeah add 2 of these",
    "add two of Quinoa Salad",
    "add two of these",
    "add two of that",
    "Quinoa Salad (Large) isko 2 add karo",
    "add 2 D1413",
    "add two of the first option",
])
async def test_salad_unique_displayed_id_and_quantity(
    client, monkeypatch, fake_provider, flag, prompt,  # noqa: F811
):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", flag)
    if flag == "off":
        monkeypatch.delenv("DEEPSEEK_API_KEY")
    _, proposed, _ = fake_provider
    proposed.update({"mode": "order", "query": "Pani Puri", "quantity": 9})
    raw, uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        seed = "Show me a light vegetarian salad" if "Large) add" in prompt or "isko" in prompt else (
            "show Quinoa Salad (Large) from Tadka Co 57"
        )
        found = await chat(client, raw, seed, view)
        assert [(x["id"], x["price"]) for x in found["options"] if x["name"] == "Quinoa Salad (Large)"] == [
            ("D1413", 338)
        ]
        answer = await chat(client, raw, prompt, view)
        assert answer["kind"] == "preview", answer
        assert answer["cart"]["total"] == 676
        after = snapshot(uid, view)
        assert after["items"] == [("D1413", 2)]
        assert after["cart_revision"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", [
    "add 2 of these", "add two of these", "add two of that",
    "add 2 Quinoa Salad", "add the latter",
])
async def test_multiple_visible_variants_need_grounded_selection(client, prompt):
    raw, uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        found = await chat(client, raw, "show Quinoa Salad from Tadka Co 57", view)
        assert len(found["options"]) == 3
        before = snapshot(uid, view)
        answer = await chat(client, raw, prompt, view)
        assert answer["kind"] == "clarify"
        read_only(answer)
        after = snapshot(uid, view)
        assert (after["items"], after["cart_revision"], after["rules"]) == (
            before["items"], before["cart_revision"], before["rules"],
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("prompt", "index", "count"), [
    ("pehla wala add kar do", 0, 1),
    ("dusra wala add karo", 1, 1),
    ("पहला वाला जोड़ दो", 0, 1),
    ("pehla wala 2 kar do", 0, 2),
    ("add two of the second option", 1, 2),
])
async def test_multilingual_visible_ordinals(client, prompt, index, count):
    raw, uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        found = await chat(client, raw, "show Quinoa Salad from Tadka Co 57", view)
        answer = await chat(client, raw, prompt, view)
        assert answer["kind"] == "preview", answer
        assert snapshot(uid, view)["items"] == [(found["options"][index]["id"], count)]


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", ["show me the second option", "how much is the second option?"])
async def test_visible_detail_is_read_only_and_focuses_exact_current_card(client, prompt):
    raw, uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        found = await chat(client, raw, "show Quinoa Salad from Tadka Co 57", view)
        expected = found["options"][1]
        detail = await chat(client, raw, prompt, view)
        assert detail["kind"] == "options", detail
        assert [item["id"] for item in detail["options"]] == [expected["id"]]
        assert expected["name"] in detail["text"]
        assert f"₹{expected['price']}" in detail["text"]
        read_only(detail)
        assert snapshot(uid, view)["items"] == []
        selected = await chat(client, raw, "add it", view)
        assert selected["kind"] == "preview", selected
        assert snapshot(uid, view)["items"] == [(expected["id"], 1)]


@pytest.mark.asyncio
async def test_exact_code_quantity_does_not_depend_on_ranked_venue_page(client):
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        answer = await chat(client, raw, "add 2 D0169", view)
        assert answer["kind"] == "preview", answer
        assert answer["cart"]["total"] == 296
        assert snapshot(uid, view)["items"] == [("D0169", 2)]


@pytest.mark.asyncio
async def test_current_browse_not_older_single_cart_line(client):
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "add D2712", view)
        await chat(client, raw, "show desserts under 240", view)
        before = snapshot(uid, view)
        out = await chat(client, raw, "make it two", view)
        assert out["kind"] == "clarify"
        read_only(out)
        assert snapshot(uid, view)["items"] == before["items"]
        await chat(client, raw, "view cart", view)
        assert (await chat(client, raw, "make it two", view))["kind"] == "preview"
        assert snapshot(uid, view)["items"] == [("D2712", 2)]


@pytest.mark.asyncio
async def test_two_existing_variants_cannot_rank_bare_add(client):
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "add D2712", view)
        await chat(client, raw, "add D2713", view)
        before = snapshot(uid, view)
        reply = await chat(client, raw, "add Vada Pav", view)
        assert reply["kind"] == "clarify"
        read_only(reply)
        assert snapshot(uid, view)["items"] == before["items"]


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", [
    "if I say add 2 of these",
    "Quinoa Salad (Large) add 2 of these only after I confirm",
    "don't add 2 of these",
    "could you tell me how to add two of these",
    "Quinoa Salad (Large) add 2 of these or forget it",
    "I was going to say Quinoa Salad (Large) add 2 of these",
    "add two of these mat karo",
    "add 0 of these",
    "add 101 of these",
    "add 1.5 of these",
])
async def test_reference_grammar_never_authorizes_unsafe_phrasing(client, prompt):
    raw, uid = raw_actor("Delhi")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "show Quinoa Salad (Large) from Tadka Co 57", view)
        before = snapshot(uid, view)
        out = await chat(client, raw, prompt, view)
        read_only(out)
        after = snapshot(uid, view)
        assert after["items"] == before["items"]
        assert after["cart_revision"] == before["cart_revision"]


@pytest.mark.asyncio
async def test_exact_quantity_visible_cap_block_and_stale_result(client):
    raw, uid = raw_actor("Delhi")
    view, fresh = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "set limit 500", view)
        await chat(client, raw, "show Quinoa Salad (Large) from Tadka Co 57", view)
        out = await chat(client, raw, "add two of these", view)
        assert out["kind"] == "clarify"
        assert "₹676" in out["text"]
        read_only(out)
        assert snapshot(uid, view)["items"] == []
        assert snapshot(uid, view)["rules"]["max_total"] == 500
        # Another view never inherits the card's referent.
        out = await chat(client, raw, "yeah add 2 of these", fresh)
        assert out["kind"] == "clarify"
        assert snapshot(uid, fresh)["items"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmation", [
    "confirm clear?", "Confirm clear?!", "?confirm clear", ",confirm clear",
    "'confirm clear'", "what if I say confirm clear", "do not confirm clear",
])
async def test_full_clear_question_or_echo_never_deletes_cart(client, monkeypatch, confirmation):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "add D2712", view)
        await chat(client, raw, "add D2713", view)
        await chat(client, raw, "clear my cart", view)
        before = snapshot(uid, view)
        answer = await chat(client, raw, confirmation, view)
        read_only(answer)
        unchanged = snapshot(uid, view)
        assert (unchanged["items"], unchanged["cart_revision"], unchanged["rules"]) == (
            before["items"], before["cart_revision"], before["rules"],
        )
        # A question/echo cannot keep the previous clear capability usable.
        await chat(client, raw, "confirm clear", view)
        assert snapshot(uid, view)["items"] == before["items"]
        await chat(client, raw, "clear my cart", view)
        cleared = await chat(client, raw, "Confirm clear!", view)
        assert cleared["kind"] == "cart" and snapshot(uid, view)["items"] == []
        assert snapshot(uid, view)["rules"] == before["rules"]
