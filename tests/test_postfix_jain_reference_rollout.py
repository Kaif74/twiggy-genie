"""Hindi/Hinglish quantity-first commands require exact visible dish proof."""
from datetime import datetime
from uuid import uuid4

import pytest

from genie import agent as agent_mod
from genie import app as a
from genie import db as d
from tests.test_api_mcp import web_user
from tests.test_cart_reference_rollout import chat, read_only
from tests.test_contextual_replies import fake_provider  # noqa: F401
from tests.test_visible_chat_scope import snapshot


def actor(diet="veg"):
    raw, _ = web_user(city="Delhi", address="Synthetic Delhi 110001", diet=diet, budget=1500)
    with d.transaction(False) as db:
        return raw, d.identify(db, raw).id


def mode(monkeypatch, flag):
    monkeypatch.setenv("GENIE_CONVERSATION_MODE", flag)
    if flag == "off":
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)


async def jain_menu(client, raw, view, provider_fixture):
    calls, proposal, _ = provider_fixture
    proposal.update({"mode": "search", "diet": "jain", "cuisine": "", "query": "", "language": "hi"})
    shown = await chat(client, raw, "kuch jain food available hai kya?", view)
    # Broad recommendations intentionally vary with the current meal period.
    # Verify the real Jain browse before narrowing to one unambiguous result.
    assert shown["kind"] == "options" and shown["options"]
    assert all(row["jain_friendly"] and d.DISH[row["id"]]["jain_friendly"] for row in shown["options"])
    read_only(shown)
    shown = await chat(
        client, raw, "show Jain Jeera Rice from Tadka Express 33 with dish rating at least 4.5", view,
    )
    assert shown["kind"] == "options"
    assert [(row["id"], row["price"]) for row in shown["options"]] == [("D0805", 231)]
    assert all(row["jain_friendly"] and d.DISH[row["id"]]["jain_friendly"] for row in shown["options"])
    read_only(shown)
    # A bad model cannot invent an item/count for a literal current selection.
    proposal.update({"mode": "order", "query": "Pani Puri", "quantity": 9})
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("prompt", [
    "2 jeera rice order kardo",
    "do jeera rice order kar do",
    "2 Jeera Rice add karo",
    "२ Jeera Rice ऑर्डर कर दो",
])
async def test_quantity_first_exact_card_preserves_jain_diet(
    client, monkeypatch, fake_provider, flag, prompt,  # noqa: F811
):
    mode(monkeypatch, flag)
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        calls = await jain_menu(client, raw, view, fake_provider)
        before = snapshot(uid, view)
        assert before["chat"]["result_set"]["frame"]["diet"] == "jain"
        count_before = len(calls)
        out = await chat(client, raw, prompt, view)
        assert out["kind"] == "preview", out
        assert out["cart"]["total"] == 462
        assert len(calls) == count_before
        after = snapshot(uid, view)
        assert after["items"] == [("D0805", 2)]
        assert after["cart_revision"] > before["cart_revision"]
        assert after["rules"].get("diet") == "jain"
        assert not any(t["name"] == "place_order" for t in out["trace"])


@pytest.mark.asyncio
@pytest.mark.parametrize("rank_hour", [9, 13, 17, 20], ids=["breakfast", "lunch", "snack", "dinner"])
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_jain_selection_across_meal_periods(client, monkeypatch, fake_provider, flag, rank_hour):  # noqa: F811
    # Freeze only the ranker's module-local datetime, not wall-clock expiry,
    # DB timestamps, request replay, policy or commerce. All four real ranking
    # branches execute with their natural scores and the actual pinned menu.
    class MealClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 27, rank_hour, 15, tzinfo=tz)

    monkeypatch.setattr(agent_mod, "datetime", MealClock)
    mode(monkeypatch, flag)
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        empty = snapshot(uid, view)
        calls = await jain_menu(client, raw, view, fake_provider)
        before = snapshot(uid, view)
        assert (before["items"], before["cart_revision"], before["rules"]) == (
            empty["items"], empty["cart_revision"], empty["rules"],
        )
        assert before["chat"]["result_set"]["frame"]["diet"] == "jain"
        count_before = len(calls)
        out = await chat(client, raw, "2 jeera rice order kardo", view)
        assert out["kind"] == "preview" and out["cart"]["total"] == 462
        assert len(calls) == count_before
        after = snapshot(uid, view)
        assert after["items"] == [("D0805", 2)]
        assert after["cart_revision"] > before["cart_revision"]
        assert after["rules"].get("diet") == "jain"
        assert not any(t["name"] == "place_order" for t in out["trace"])


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
@pytest.mark.parametrize("prompt", [
    "2 jeera rice special order kardo",
    "add two of these",
])
async def test_special_card_binding_after_exact_read(
    client, monkeypatch, fake_provider, flag, prompt,  # noqa: F811
):
    mode(monkeypatch, flag)
    raw, uid = actor("jain")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        shown = await chat(client, raw, "show Jeera Rice Special from Tadka Express 33", view)
        assert [row["id"] for row in shown["options"]] == ["D0819"]
        out = await chat(client, raw, prompt, view)
        assert out["kind"] == "preview", out
        assert out["cart"]["total"] == 368
        assert snapshot(uid, view)["items"] == [("D0819", 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_duplicate_variant_request_clarifies_instead_of_ranking(
    client, monkeypatch, fake_provider, flag,  # noqa: F811
):
    mode(monkeypatch, flag)
    raw, uid = actor("jain")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        shown = await chat(client, raw, "show Jeera Rice from Tadka Express 33", view)
        assert len(shown["options"]) > 1
        before = snapshot(uid, view)
        out = await chat(client, raw, "2 jeera rice order kardo", view)
        assert out["kind"] == "clarify"
        read_only(out)
        after = snapshot(uid, view)
        assert (after["items"], after["cart_revision"], after["rules"]) == (
            before["items"], before["cart_revision"], before["rules"],
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_exact_postfix_code_is_not_a_ranked_order(
    client, monkeypatch, fake_provider, flag,  # noqa: F811
):
    mode(monkeypatch, flag)
    raw, uid = actor("jain")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        out = await chat(client, raw, "2 D0819 order kardo", view)
        assert out["kind"] == "preview", out
        assert out["cart"]["total"] == 368
        assert snapshot(uid, view)["items"] == [("D0819", 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "full"])
@pytest.mark.parametrize("prompt", [
    "2 jeera rice order mat kardo",
    "if I say 2 jeera rice order kardo",
    "2 jeera rice aur 1 dosa order kardo",
    "2 jeera rice order kardo aur add 1 dosa",
    "0 jeera rice order kardo",
    "1.5 jeera rice order kardo",
    "101 jeera rice order kardo",
    "2 jeera rice special order kardo",
    "2 D0801 order kardo",
    "2 Dal Makhani order kardo",
])
async def test_postfix_negative_incomplete_or_unshown_never_writes(
    client, monkeypatch, fake_provider, flag, prompt,  # noqa: F811
):
    mode(monkeypatch, flag)
    raw, uid = actor()
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await jain_menu(client, raw, view, fake_provider)
        before = snapshot(uid, view)
        out = await chat(client, raw, prompt, view)
        read_only(out)
        after = snapshot(uid, view)
        assert after["items"] == before["items"] == []
        assert after["cart_revision"] == before["cart_revision"]
        assert after["rules"] == before["rules"]



@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_postfix_respects_original_card_cap(client, monkeypatch, fake_provider, flag):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = actor("jain")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        shown = await chat(client, raw, "show Jeera Rice Special under 250 from Tadka Express 33", view)
        assert [row["id"] for row in shown["options"]] == ["D0819"]
        before = snapshot(uid, view)
        out = await chat(client, raw, "2 jeera rice special order kardo", view)
        assert out["kind"] == "clarify"
        assert "₹184" in out["text"] and "₹368" in out["text"]
        read_only(out)
        after = snapshot(uid, view)
        assert (after["items"], after["cart_revision"], after["rules"]) == (
            before["items"], before["cart_revision"], before["rules"],
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["off", "verified", "full"])
async def test_profile_jain_rejects_non_jain_direct_code(client, monkeypatch, fake_provider, flag):  # noqa: F811
    mode(monkeypatch, flag)
    raw, uid = actor("jain")
    view = uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        before = snapshot(uid, view)
        out = await chat(client, raw, "2 D0801 order kardo", view)
        assert out["kind"] in ("blocked", "clarify")
        after = snapshot(uid, view)
        assert after["items"] == before["items"] == []
        assert after["cart_revision"] == before["cart_revision"]
        assert not any(t["name"] == "place_order" for t in out["trace"])


@pytest.mark.asyncio
async def test_postfix_stale_card_after_other_view_action(client, monkeypatch, fake_provider):  # noqa: F811
    mode(monkeypatch, "full")
    raw, uid = actor()
    view, other = uuid4().hex, uuid4().hex
    async with a.app.router.lifespan_context(a.app):
        await jain_menu(client, raw, view, fake_provider)
        assert (await chat(client, raw, "add D0819", other))["kind"] == "preview"
        before = snapshot(uid, view)
        out = await chat(client, raw, "2 jeera rice order kardo", view)
        assert out["kind"] in ("clarify", "blocked")
        read_only(out)
        assert snapshot(uid, view)["items"] == before["items"] == [("D0819", 1)]
