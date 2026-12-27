"""Actual API cart edits; whole-clause grounding and scope are required."""
from uuid import uuid4

import pytest

from genie import app as a
from genie import conversation_runtime as runtime
from genie import db as d
from tests.test_cart_reference_rollout import chat, raw_actor, read_only
from tests.test_contextual_replies import fake_provider  # noqa: F401
from tests.test_visible_chat_scope import snapshot


@pytest.fixture
def synthetic_runtime(monkeypatch, fake_provider):  # noqa: F811
    calls = []

    async def provider(body, usage, user_id, config, decode):
        text = body["messages"][-1]["content"].casefold()
        calls.append(text)
        expected = {
            "one more": ("increment", "", 1),
            "ek aur daal do": ("increment", "", 1),
            "iski quantity teen kar dena": ("set_total", "", 3),
            "make it two": ("set_total", "", 2),
            "make it 3": ("set_total", "", 3),
            "isko 2 kardo": ("set_total", "", 2),
        }
        op, target, count = expected.get(text, ("unsupported", "", 0))
        return runtime.Interpretation(operation=op, subject=target, value=count)

    monkeypatch.setattr(runtime, "request_tool", provider)
    return calls


def configure(monkeypatch, mode):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", mode)
    if mode == "off":
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "verified", "full"])
@pytest.mark.parametrize(("prompt", "quantity", "expected"), [
    ("change the quantity to 3", 1, [("D2712", 3)]),
    ("iski quantity teen kar dena", 1, [("D2712", 3)]),
    ("one more", 1, [("D2712", 2)]),
    ("ek aur daal do", 1, [("D2712", 2)]),
    ("decrease the quantity by one", 3, [("D2712", 2)]),
    ("remove one Vada Pav", 3, [("D2712", 2)]),
    ("remove one Vada Pav", 1, []),
    ("just remove the vada pav from the cart", 1, []),
    ("remove Vada Pav from my cart", 1, []),
    ("isko hata do", 1, []),
    ("इसको हटा दो", 1, []),
    ("isko D2713 se replace kar do", 1, [("D2713", 1)]),
])
async def test_natural_language_edits_bind_one_owned_line(
    client, monkeypatch, synthetic_runtime, mode, prompt, quantity, expected
):
    configure(monkeypatch, mode)
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        seed = "add D2712" if quantity == 1 else "add 3 D2712"
        assert (await chat(client, raw, seed, view))["kind"] == "preview"
        before = snapshot(uid, view)
        assert before["items"] == [("D2712", quantity)]
        reply = await chat(client, raw, prompt, view)
        assert reply["kind"] == ("preview" if expected else "cart"), reply
        after = snapshot(uid, view)
        assert after["items"] == expected
        assert after["cart_revision"] > before["cart_revision"]
        if expected:
            assert reply["cart"]["total"] == sum(
                d.DISH[did]["price"] * count for did, count in expected
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(("prompt", "multi", "browse"), [
    ("remove one Vada Pav", True, False),
    ("decrease the quantity by one", True, False),
    ("remove 3 Vada Pav", False, False),
    ("isko hata do", False, True),
    ("remove it", False, True),
    ("isko Vada Pav Combo se replace kar do", False, True),
    ("isko Vada Pav Combo se replace kar do", False, False),
    ("one more", False, True),
    ("don't remove one Vada Pav", False, False),
    ("isko hata mat do", False, False),
    ("isko mat hata do", False, False),
    ("इसको हटा मत दो", False, False),
    ("इसको मत हटाओ", False, False),
    ("if I ask, remove one Vada Pav", False, False),
    ("remove one Vada Pav and add a dosa", False, False),
])
async def test_unresolved_or_nonaffirmative_edits_stay_read_only(
    client, monkeypatch, synthetic_runtime, prompt, multi, browse
):
    configure(monkeypatch, "full")
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "add D2712", view)
        if multi:
            await chat(client, raw, "add D2713", view)
        if browse:
            found = await chat(client, raw, "any vada pav options", view)
            assert found["kind"] == "options", found
        before = snapshot(uid, view)
        reply = await chat(client, raw, prompt, view)
        read_only(reply)
        after = snapshot(uid, view)
        assert (after["items"], after["cart_revision"], after["rules"]) == (
            before["items"], before["cart_revision"], before["rules"],
        )



@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize(("prompt", "allergens"), [
    ("isko hata mat do, I am allergic to dairy", {"dairy"}),
    ("I am allergic to dairy, isko hata mat do", {"dairy"}),
    ("isko hata mat do aur no peanuts", {"peanut"}),
    ("इसको हटा मत दो, I am allergic to dairy", {"dairy"}),
    ("इसको हटा मत दो, मुझे दूध से एलर्जी है", {"dairy"}),
    ("isko mat hata do but I am allergic to dairy", {"dairy"}),
])
async def test_cart_opt_out_does_not_ignore_separately_stated_allergy(
    client, monkeypatch, synthetic_runtime, flag, prompt, allergens
):
    configure(monkeypatch, flag)
    raw, uid = raw_actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await chat(client, raw, "add D2712", view)
        before = snapshot(uid, view)
        reply = await chat(client, raw, prompt, view)
        read_only(reply)
        after = snapshot(uid, view)
        assert after["items"] == before["items"]
        assert set(after["rules"].get("allergens", [])) == allergens
        # A real independently stated allergen persists; invented "hata"
        # must not produce an unresolved hold or extra restriction.
        assert not after["rules"].get("unverified_restriction")
        assert not after["chat"].get("unverified_restrictions")


@pytest.mark.parametrize(("prompt", "known", "unknown"), [
    ("isko hata mat do", set(), set()),
    ("इसको हटा मत दो", set(), set()),
    ("peanuts mat do", {"peanut"}, set()),
    ("isko hata mat do, peanuts mat do", {"peanut"}, set()),
    ("I am allergic to hata", set(), {"hata"}),
    ("isko hata mat do, I am allergic to hata", set(), {"hata"}),
    ("avoid showing my favourite, I am allergic to dairy", {"dairy"}, set()),
    ("isko hata mat do aur I am allergic to dairy", {"dairy"}, set()),
    ("I am allergic to dairy aur isko hata mat do", {"dairy"}, set()),
    ("isko hata mat do aur मुझे दूध से एलर्जी है", {"dairy"}, set()),
])
def test_complete_opt_out_mask_never_drops_named_restrictions(prompt, known, unknown):
    from genie.intent import food_declaration

    declared = food_declaration(prompt)
    assert declared.allergens == known
    assert declared.unknown == unknown
