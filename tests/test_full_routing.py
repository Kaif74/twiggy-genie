"""Public HTTP checks for full routing with an isolated synthetic provider."""

import pytest

from genie.app import app
from tests.test_conversation_runtime import ask, chat, provider  # noqa: F401


@pytest.fixture
async def full(chat, monkeypatch):  # noqa: F811
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
    return chat


async def test_clear_is_one_shot_and_keeps_policy(full):
    await ask(full, "set limit 1000")
    await ask(full, "add D0001")
    await ask(full, "add D0005")
    before = (await full.get("/api/cart")).json()
    assert len(before["items"]) == 2
    assert (await ask(full, "clear my cart"))["kind"] == "clarify"
    assert (await full.get("/api/cart")).json()["items"] == before["items"]
    cleared = await ask(full, "confirm clear", "clear-once-1234")
    assert cleared["kind"] == "cart" and not cleared["cart"]["items"]
    assert cleared["cart"]["order_limit"] == 1000
    assert (await ask(full, "confirm clear", "clear-once-1234"))["cart"] == cleared[
        "cart"
    ]
    assert (await ask(full, "confirm clear"))["kind"] == "clarify"
    assert not (await full.get("/api/orders")).json()


async def test_clear_is_not_checkout_and_expires_on_change(full):
    await ask(full, "add D0001")
    await ask(full, "clear my cart")
    assert (await ask(full, "yes"))["kind"] == "clarify"
    assert (await ask(full, "confirm clear"))["kind"] == "clarify"
    await ask(full, "clear cart")
    (await full.post("/api/cart/items", json={"dish_id": "D0005"})).raise_for_status()
    assert (await ask(full, "confirm clear"))["kind"] == "clarify"
    assert len((await full.get("/api/cart")).json()["items"]) == 2
    assert not (await full.get("/api/orders")).json()


async def test_full_constrained_reads_and_compound(full, monkeypatch):
    calls = provider(monkeypatch)
    drinks = await ask(full, "under 100 kuch peene ko hai kya?")
    assert drinks["kind"] == "no_match"
    for prompt in (
        "No biryani, any other food under 200?",
        "no biryani, any other food under 200",
    ):
        reply = await ask(full, prompt)
        assert reply["usage"]["conversation_path"] == "catalogue_constraints"
        assert reply["options"] and all(
            o["price"] < 200 and "biryani" not in o["name"].lower()
            for o in reply["options"]
        )
    assert (await ask(full, "add one vada pav aur isko 2 kardena"))["kind"] == "clarify"
    assert not (await full.get("/api/cart")).json()["items"]
    assert not calls


async def test_filter_ack_and_followup(full, monkeypatch):
    provider(monkeypatch, ("browse", "Desserts", 250), ("refine", "", 160))
    await ask(full, "show me desserts under 250")
    assert (await ask(full, "hmm okay"))["kind"] == "clarify"
    reply = await ask(full, "what about under 160")
    assert reply["options"] and all(
        row["cuisine"] == "Desserts" and row["price"] < 160 for row in reply["options"]
    )


async def test_quantity_short_form(full, monkeypatch):
    provider(monkeypatch, ("set_total", "", 2))
    await ask(full, "add D0001")
    answer = await ask(full, "isko 2 kardo")
    assert answer["kind"] == "preview" and answer["cart"]["total"] == 686


async def test_clear_cannot_cross_view_or_group(full):
    import json
    import uuid

    async def send(text, view, cart=None):
        async with app.router.lifespan_context(app):
            result = await full.post(
                "/api/chat",
                json={
                    "request_id": uuid.uuid4().hex,
                    "text": text,
                    "view_id": view,
                    "cart_id": cart,
                },
            )
        return json.loads(result.raise_for_status().text.splitlines()[-1])["done"]

    await ask(full, "add D0001")
    view = uuid.uuid4().hex
    assert (await send("clear cart", view))["kind"] == "clarify"
    assert (await send("confirm clear", uuid.uuid4().hex))["kind"] == "clarify"
    group = (
        (await full.post("/api/groups", json={})).raise_for_status().json()["cart_id"]
    )
    (
        await full.post("/api/cart/items", json={"dish_id": "D0001", "cart_id": group})
    ).raise_for_status()
    for text in ("clear my cart", "confirm clear"):
        assert (await send(text, view, group))["kind"] == "clarify"
    assert (await full.get("/api/cart", params={"cart_id": group})).json()[
        "total"
    ] == 343
    assert (await full.get("/api/cart")).json()["total"] == 343


async def test_mode_rollback(full, monkeypatch):
    await ask(full, "add D0001")
    await ask(full, "clear my cart")
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "verified")
    await ask(full, "cart")
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", "full")
    assert (await ask(full, "confirm clear"))["kind"] == "clarify"
    assert (await full.get("/api/cart")).json()["total"] == 343
